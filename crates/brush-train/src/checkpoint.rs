//! Training checkpoints: the splats plus everything the trainer needs to carry
//! on from the same step (Adam moments, step count, growth state), so a run
//! that stopped — out of GPU memory, a crash, a reboot — resumes instead of
//! starting over.
//!
//! File layout: `HSCK` magic, `u32` format version, `u64` header length, a
//! JSON header, then the tensors' raw little-endian bytes in header order.
//! Every tensor's first dimension is the splat count, so rows can be dropped
//! on the host (see [`TrainCheckpoint::keep_rows`]).

use anyhow::{Context, bail, ensure};
use serde::{Deserialize, Serialize};

const MAGIC: &[u8; 4] = b"HSCK";
const VERSION: u32 = 1;

#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct BlobInfo {
    pub name: String,
    pub shape: Vec<usize>,
    /// Bytes per element (always 4 today: f32, or bf16 pairs packed in f32).
    pub elem: usize,
}

#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct MomentInfo {
    pub time: usize,
    pub packed: bool,
}

#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct Header {
    /// First step to run when resuming.
    pub iter: u32,
    pub step_count: u32,
    pub num_splats: u32,
    pub sh_degree: u32,
    pub max_sh_degree: u32,
    pub render_mip: bool,
    pub growth_budget_base: Option<u32>,
    pub mem_cap: Option<u32>,
    pub bounds_center: [f32; 3],
    pub bounds_extent: [f32; 3],
    /// Training time spent before the checkpoint, for reporting.
    pub elapsed_secs: f64,
    /// Adam moments per parameter (transforms, sh, opacity); `None` before the
    /// first optimizer step.
    pub moments: [Option<MomentInfo>; 3],
    pub blobs: Vec<BlobInfo>,
}

/// A checkpoint read from disk, held on the host until the trainer restores it.
pub struct TrainCheckpoint {
    pub(crate) header: Header,
    pub(crate) data: Vec<Vec<u8>>,
}

impl TrainCheckpoint {
    /// First step to run when resuming.
    pub fn next_iter(&self) -> u32 {
        self.header.iter
    }

    pub fn num_splats(&self) -> u32 {
        self.header.num_splats
    }

    pub fn elapsed_secs(&self) -> f64 {
        self.header.elapsed_secs
    }

    pub(crate) fn blob(&self, name: &str) -> Option<(&BlobInfo, &[u8])> {
        let i = self.header.blobs.iter().position(|b| b.name == name)?;
        Some((&self.header.blobs[i], &self.data[i]))
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let header = serde_json::to_vec(&self.header).expect("checkpoint header serializes");
        let body: usize = self.data.iter().map(Vec::len).sum();
        let mut out = Vec::with_capacity(16 + header.len() + body);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&(header.len() as u64).to_le_bytes());
        out.extend_from_slice(&header);
        for d in &self.data {
            out.extend_from_slice(d);
        }
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> anyhow::Result<Self> {
        ensure!(bytes.len() >= 16, "checkpoint file is too short");
        ensure!(&bytes[0..4] == MAGIC, "not a training checkpoint");
        let version = u32::from_le_bytes(bytes[4..8].try_into()?);
        if version != VERSION {
            bail!("unsupported checkpoint version {version}");
        }
        let header_len = u64::from_le_bytes(bytes[8..16].try_into()?) as usize;
        let header_end = 16usize
            .checked_add(header_len)
            .filter(|&e| e <= bytes.len())
            .context("checkpoint header is truncated")?;
        let header: Header =
            serde_json::from_slice(&bytes[16..header_end]).context("bad checkpoint header")?;
        let mut data = Vec::with_capacity(header.blobs.len());
        let mut at = header_end;
        for b in &header.blobs {
            ensure!(
                b.shape.first() == Some(&(header.num_splats as usize)),
                "tensor {} does not have one row per splat",
                b.name
            );
            let len = b.shape.iter().product::<usize>() * b.elem;
            let end = at
                .checked_add(len)
                .filter(|&e| e <= bytes.len())
                .with_context(|| format!("checkpoint tensor {} is truncated", b.name))?;
            data.push(bytes[at..end].to_vec());
            at = end;
        }
        ensure!(at == bytes.len(), "checkpoint has trailing bytes");
        Ok(Self { header, data })
    }

    /// Keep only the given splat rows (in the given order) in every tensor.
    pub(crate) fn keep_rows(&mut self, rows: &[usize]) {
        let n = self.header.num_splats as usize;
        for (b, d) in self.header.blobs.iter_mut().zip(self.data.iter_mut()) {
            let row = d.len() / n.max(1);
            let mut out = Vec::with_capacity(rows.len() * row);
            for &r in rows {
                out.extend_from_slice(&d[r * row..(r + 1) * row]);
            }
            *d = out;
            b.shape[0] = rows.len();
        }
        self.header.num_splats = rows.len() as u32;
    }
}

/// Indices of the `keep` rows with the highest raw (logit) opacity, in their
/// original order.
pub(crate) fn most_opaque(raw_opacity: &[f32], keep: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..raw_opacity.len()).collect();
    if keep < idx.len() {
        idx.select_nth_unstable_by(keep, |&a, &b| {
            raw_opacity[b]
                .partial_cmp(&raw_opacity[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        idx.truncate(keep);
        idx.sort_unstable();
    }
    idx
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> TrainCheckpoint {
        let n = 4usize;
        let opac: Vec<f32> = vec![0.5, -2.0, 3.0, 1.0];
        let tr: Vec<f32> = (0..n * 2).map(|v| v as f32).collect();
        TrainCheckpoint {
            header: Header {
                iter: 700,
                step_count: 700,
                num_splats: n as u32,
                sh_degree: 0,
                max_sh_degree: 0,
                render_mip: false,
                growth_budget_base: Some(3),
                mem_cap: None,
                bounds_center: [0.0; 3],
                bounds_extent: [1.0; 3],
                elapsed_secs: 12.5,
                moments: [None, None, Some(MomentInfo { time: 699, packed: false })],
                blobs: vec![
                    BlobInfo { name: "transforms".into(), shape: vec![n, 2], elem: 4 },
                    BlobInfo { name: "opacity".into(), shape: vec![n], elem: 4 },
                ],
            },
            data: vec![
                tr.iter().flat_map(|v| v.to_le_bytes()).collect(),
                opac.iter().flat_map(|v| v.to_le_bytes()).collect(),
            ],
        }
    }

    #[test]
    fn round_trips_and_rejects_damage() {
        let ck = sample();
        let bytes = ck.to_bytes();
        let back = TrainCheckpoint::from_bytes(&bytes).expect("reads back");
        assert_eq!(back.next_iter(), 700);
        assert_eq!(back.data, ck.data);
        assert!(TrainCheckpoint::from_bytes(&bytes[..bytes.len() - 1]).is_err());
        assert!(TrainCheckpoint::from_bytes(b"nope").is_err());
    }

    #[test]
    fn trims_to_most_opaque_rows() {
        let mut ck = sample();
        let rows = most_opaque(&[0.5, -2.0, 3.0, 1.0], 2);
        assert_eq!(rows, vec![2, 3]);
        ck.keep_rows(&rows);
        assert_eq!(ck.num_splats(), 2);
        let (_, tr) = ck.blob("transforms").unwrap();
        let tr: Vec<f32> = tr.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(tr, vec![4.0, 5.0, 6.0, 7.0]);
    }
}
