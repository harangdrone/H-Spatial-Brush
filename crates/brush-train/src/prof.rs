//! Per-stage step timing for speed work (H-Spatial).
//!
//! Off unless `HS_PROFILE=<first_step>:<num_steps>` is set. Inside that window
//! every [`mark`] waits for the GPU (`device.sync()`) and books the time since
//! the previous mark to the named stage, so stage times are real GPU + CPU
//! time. The syncs remove CPU/GPU overlap, so the window runs slower than a
//! normal step; compare the window's per-step total with an unprofiled run.
//!
//! `HS_PROFILE_OUT=<file.json>` writes the summary as JSON when the window
//! closes; the summary is also logged.

use std::sync::Mutex;

use burn::tensor::Device;
use web_time::Instant;

#[derive(Default)]
struct Stage {
    name: &'static str,
    total_s: f64,
    count: u32,
}

#[derive(Default)]
struct State {
    window: Option<(u32, u32)>,
    active: bool,
    done: bool,
    last: Option<Instant>,
    window_start: Option<Instant>,
    steps: u32,
    splats_sum: f64,
    stages: Vec<Stage>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn with<R>(f: impl FnOnce(&mut State) -> R) -> R {
    let mut guard = STATE.lock().expect("profiler lock");
    let state = guard.get_or_insert_with(|| {
        let window = std::env::var("HS_PROFILE").ok().and_then(|v| {
            let (a, b) = v.split_once(':')?;
            Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
        });
        State {
            window,
            ..Default::default()
        }
    });
    f(state)
}

/// True while the profile window is open.
pub fn active() -> bool {
    with(|s| s.active)
}

/// Call at the start of every training step (`iter` = steps done so far).
/// Opens the window at its first step and returns true while it is open.
pub fn begin_step(device: &Device, iter: u32, num_splats: u32) -> bool {
    let open = with(|s| {
        let Some((first, len)) = s.window else {
            return false;
        };
        if s.done {
            return false;
        }
        if iter >= first && iter < first + len {
            s.active = true;
            true
        } else {
            false
        }
    });
    if open {
        let _ = device.sync();
        with(|s| {
            let now = Instant::now();
            s.window_start.get_or_insert(now);
            s.last = Some(now);
            s.steps += 1;
            s.splats_sum += num_splats as f64;
        });
    }
    open
}

/// Book the time since the previous mark to `name` (waits for the GPU first).
pub fn mark(device: &Device, name: &'static str) {
    if !active() {
        return;
    }
    let _ = device.sync();
    with(|s| {
        let now = Instant::now();
        let dt = s.last.map_or(0.0, |l| (now - l).as_secs_f64());
        s.last = Some(now);
        if let Some(stage) = s.stages.iter_mut().find(|st| st.name == name) {
            stage.total_s += dt;
            stage.count += 1;
        } else {
            s.stages.push(Stage {
                name,
                total_s: dt,
                count: 1,
            });
        }
    });
}

/// Call after the last mark of a step. Closes the window after its last step
/// and returns the summary once.
pub fn end_step(iter_done: u32) -> Option<String> {
    with(|s| {
        if !s.active {
            return None;
        }
        let (first, len) = s.window?;
        if iter_done < first + len {
            return None;
        }
        s.active = false;
        s.done = true;
        let wall = s.window_start.map_or(0.0, |t| t.elapsed().as_secs_f64());
        let steps = s.steps.max(1) as f64;
        let booked: f64 = s.stages.iter().map(|st| st.total_s).sum();
        let mut text = format!(
            "HS_PROFILE steps {first}..{} ({} steps, mean splats {:.0}): {:.2} ms/step synced\n",
            first + len,
            s.steps,
            s.splats_sum / steps,
            wall / steps * 1e3
        );
        let mut json = format!(
            "{{\"first\": {first}, \"steps\": {}, \"mean_splats\": {:.0}, \"ms_per_step\": {:.4}, \"stages\": [",
            s.steps,
            s.splats_sum / steps,
            wall / steps * 1e3
        );
        for (i, st) in s.stages.iter().enumerate() {
            let per_step = st.total_s / steps * 1e3;
            let per_call = st.total_s / st.count.max(1) as f64 * 1e3;
            text += &format!(
                "  {:<14} {:>9.3} ms/step  {:>5.1} %  ({} calls, {:.3} ms/call)\n",
                st.name,
                per_step,
                st.total_s / booked.max(1e-12) * 100.0,
                st.count,
                per_call
            );
            if i > 0 {
                json += ", ";
            }
            json += &format!(
                "{{\"name\": \"{}\", \"ms_per_step\": {per_step:.4}, \"calls\": {}, \"ms_per_call\": {per_call:.4}}}",
                st.name, st.count
            );
        }
        json += "]}\n";
        if let Ok(path) = std::env::var("HS_PROFILE_OUT") {
            let _ = std::fs::write(path, json);
        }
        Some(text)
    })
}
