"""H-Spatial engine benchmark — train the same fixed datasets with a brush-cli build and record
quality (held-out PSNR / SSIM / colour-matched PSNR), speed (s per step), peak memory, splat count and file size.

  python bench.py prepare <set> <photo folder> --root R --studio <H-SpatialStudio checkout>
  python bench.py run <set> --root R --brush <brush-cli> [--profile quick|full] [--label L] [-- extra brush args]
  python bench.py compare --root R [--set S] [--labels A B ...]

The root folder holds datasets/<set>/ (frozen undistorted photos + COLMAP poses, made once by `prepare`)
and results/ (one folder per run) plus results.csv. Nothing here depends on the H-Spatial Studio app at run time.
Needs Python 3.10+, numpy, scipy, Pillow.
"""
from __future__ import annotations

import argparse, csv, datetime as dt, glob, hashlib, json, math, os, platform, re, shutil, struct, subprocess, sys, threading, time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

HERE = Path(__file__).resolve().parent
SETS = json.loads((HERE / "sets.json").read_text(encoding="utf-8"))
IS_WIN = sys.platform.startswith("win")

# Profiles. "full" = H-Spatial Studio "High quality" (keep in sync with app/pipeline.py PRESETS / auto_splat_cap).
PROFILES = {
    "quick": dict(steps=7000, max_res=1600, sh=3, cap=None),
    "full": dict(steps=30000, max_res=16384, sh=3, cap="auto"),
}
SPLATS_PER_GB = 400_000          # app/pipeline.py
CSV_COLS = ["date", "set", "profile", "label", "engine", "engine_sha", "machine", "gpu", "steps", "done_steps", "splats",
            "ply_mb", "wall_s", "s_per_step", "peak_mem_gb", "mem_kind", "eval_images", "psnr", "ssim", "psnr_colour", "extra", "folder"]


# ── helpers ──
def sha256(p: Path, limit: int | None = None) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def ply_count(p: Path) -> int:
    with open(p, "rb") as f:
        for _ in range(64):
            line = f.readline().decode("ascii", "replace")
            if line.startswith("element vertex"):
                return int(line.split()[2])
            if line.startswith("end_header"):
                break
    return 0


def gpu_info() -> tuple[str, float | None]:
    """(name, memory GB). NVIDIA: nvidia-smi. Mac: chip name and unified memory."""
    try:
        if sys.platform == "darwin":
            name = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
            mem = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) / 1024 ** 3
            return name, mem
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True)
        name, mib = r.stdout.strip().splitlines()[0].rsplit(",", 1)
        return name.strip(), float(mib) / 1024
    except Exception:  # noqa: BLE001
        return "unknown", None


def auto_cap(train_mp: float, gpu_gb: float | None) -> int | None:
    """Same rule as H-Spatial Studio: SPLATS_PER_GB x GPU GB x min(1, sqrt(20 / training MP)), 1M..8M, rounded down to 100k.
    Mac: GPU GB = 65 % of unified memory."""
    if not gpu_gb:
        return None
    if sys.platform == "darwin":
        gpu_gb *= 0.65
    n = SPLATS_PER_GB * gpu_gb * min(1.0, math.sqrt(20.0 / max(train_mp, 0.1)))
    return int(max(1_000_000, min(8_000_000, n)) // 100_000 * 100_000)


def read_cameras(path: Path) -> dict:
    cams = {}
    with open(path, "rb") as f:
        n, = struct.unpack("<Q", f.read(8))
        npar = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5, 8: 4, 9: 5, 10: 12}
        for _ in range(n):
            cid, model, w, h = struct.unpack("<iiQQ", f.read(24))
            f.read(8 * npar[model])
            cams[cid] = dict(w=w, h=h)
    return cams


def manifest_of(ds: Path) -> dict:
    s0 = ds / "sparse" / "0"
    imgs = sorted(p.name for p in (ds / "images").rglob("*") if p.is_file() and not p.name.startswith("._"))
    return dict(images=len(imgs), sparse={f.name: sha256(f) for f in sorted(s0.glob("*.bin")) if not f.name.startswith("._")},
                image_list_sha=hashlib.sha256("\n".join(imgs).encode()).hexdigest())


def mem_sampler(proc: subprocess.Popen, out: dict, stop: threading.Event):
    """Peak memory while training. NVIDIA: whole-GPU memory.used (nvidia-smi, 1 s). Mac: read from /usr/bin/time -l afterwards."""
    if sys.platform == "darwin":
        return
    peak = 0.0
    while not stop.wait(1.0):
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10,
                               **({"creationflags": subprocess.CREATE_NO_WINDOW} if IS_WIN else {}))
            peak = max(peak, max(float(x) for x in r.stdout.split()) / 1024)
            out["peak"] = peak
        except Exception:  # noqa: BLE001
            pass


def export_watch(train_dir: Path, seen: dict, stop: threading.Event, t0: float):
    """Time each intermediate export (Brush prints no progress) and delete all but the newest."""
    while not stop.wait(1.0):
        for f in train_dir.glob("export_*.ply"):
            m = re.match(r"export_(\d+)\.ply$", f.name)
            if m and int(m.group(1)) not in seen:
                seen[int(m.group(1))] = (time.time() - t0, f)
        if len(seen) > 1:
            last = max(seen)
            for k, (_, f) in list(seen.items()):
                if k != last and f.exists():
                    try:
                        f.unlink()
                    except OSError:
                        pass


# ── scoring (numpy, same maths as H-Spatial Studio bench/gsplat/score.py) ──
def _load(p) -> np.ndarray:
    return np.asarray(Image.open(p).convert("RGB"), np.float64) / 255.0


def _ssim(a, b):
    f = lambda x: gaussian_filter(x, sigma=(1.5, 1.5, 0), truncate=3.5)  # noqa: E731  (11-px window)
    mu1, mu2 = f(a), f(b)
    s11, s22, s12 = f(a * a) - mu1 ** 2, f(b * b) - mu2 ** 2, f(a * b) - mu1 * mu2
    m = (((2 * mu1 * mu2 + 1e-4) * (2 * s12 + 9e-4)) / ((mu1 ** 2 + mu2 ** 2 + 1e-4) * (s11 + s22 + 9e-4)))
    return float(m[5:-5, 5:-5].mean())


def _psnr(a, b):
    return float(10 * np.log10(1.0 / max(np.mean((a - b) ** 2), 1e-12)))


def score(render_dir: Path, gt_dir: Path) -> dict:
    gt = {Path(p).stem.lower(): p for p in glob.glob(str(gt_dir / "**" / "*.*"), recursive=True) if not Path(p).name.startswith("._")}
    rows, per = [], []
    for r in sorted(glob.glob(str(render_dir / "**" / "*.png"), recursive=True)):
        key = Path(r).stem.lower()
        if key not in gt or "gt" in key:
            continue
        x = _load(r)
        g = Image.open(gt[key]).convert("RGB")
        if g.size != (x.shape[1], x.shape[0]):
            g = g.resize((x.shape[1], x.shape[0]), Image.BOX)
        g = np.asarray(g, np.float64) / 255.0
        X = np.concatenate([x.reshape(-1, 3), np.ones((x.shape[0] * x.shape[1], 1))], 1)
        M, *_ = np.linalg.lstsq(X, g.reshape(-1, 3), rcond=None)
        xc = np.clip(X @ M, 0, 1).reshape(x.shape)
        row = (_psnr(x, g), _ssim(x, g), _psnr(xc, g))
        rows.append(row)
        per.append(dict(image=Path(r).name, psnr=round(row[0], 3), ssim=round(row[1], 4), psnr_colour=round(row[2], 3)))
    if not rows:
        return dict(eval_images=0)
    v = np.array(rows)
    return dict(eval_images=len(v), psnr=round(float(v[:, 0].mean()), 3), ssim=round(float(v[:, 1].mean()), 4),
                psnr_colour=round(float(v[:, 2].mean()), 3), per_image=per)


# ── novel views: every 8th camera moved sideways/up and turned, rendered from the trained splats (visual check only) ──
def _q2r(q):
    w, x, y, z = q
    return np.array([[1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
                     [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
                     [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])


def _r2q(R):
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    return [w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)]


def moved_sparse(src: Path, dst: Path, shift, yaw_deg: float):
    """Copy a COLMAP model with every 8th image (by name) moved by `shift` (camera-local metres: x right, y down, z forward)
    and turned by yaw_deg. Points are kept; per-image 2D observations are dropped."""
    ims = []
    with open(src / "images.bin", "rb") as f:
        n, = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            iid, = struct.unpack("<I", f.read(4)); q = struct.unpack("<4d", f.read(32)); t = np.array(struct.unpack("<3d", f.read(24)))
            cam, = struct.unpack("<I", f.read(4))
            name = b""
            while (c := f.read(1)) != b"\0":
                name += c
            n2, = struct.unpack("<Q", f.read(8)); f.seek(n2 * 24, 1)
            ims.append([iid, q, t, cam, name])
    sel = set(sorted(range(len(ims)), key=lambda i: ims[i][4])[::8])
    a = math.radians(yaw_deg)
    Ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    dst.mkdir(parents=True, exist_ok=True)
    with open(dst / "images.bin", "wb") as f:
        f.write(struct.pack("<Q", len(ims)))
        for i, (iid, q, t, cam, name) in enumerate(ims):
            if i in sel:
                R = _q2r(q); C = -R.T @ t + R.T @ np.array(shift, float)
                R2 = Ry @ R; t = -R2 @ C; q = _r2q(R2)
            f.write(struct.pack("<I", iid) + struct.pack("<4d", *q) + struct.pack("<3d", *t) + struct.pack("<I", cam) + name + b"\0" + struct.pack("<Q", 0))
    for k in ("cameras.bin", "points3D.bin"):
        shutil.copy(src / k, dst / k)


def render_novel(brush: str, ds: Path, ply: Path, run_dir: Path, novel: dict, max_res: int, sh: int):
    nd = run_dir / "novel_ds"
    if nd.exists():
        shutil.rmtree(nd)
    nd.mkdir()
    moved_sparse(ds / "sparse" / "0", nd / "sparse" / "0", novel["shift"], novel["yaw"])
    try:
        os.symlink(ds / "images", nd / "images", target_is_directory=True)
    except OSError:                       # Windows without symlink rights → directory junction
        subprocess.run(["cmd", "/c", "mklink", "/J", str(nd / "images"), str(ds / "images")], capture_output=True)
    shutil.copy(ply, nd / "init.ply")
    out = run_dir / "novel_out"
    cmd = [brush, str(nd), "--total-train-iters", "1", "--eval-every", "1", "--eval-split-every", "8", "--eval-save-to-disk",
           "--export-every", "1000000", "--max-resolution", str(min(max_res, 1600)), "--sh-degree", str(sh), "--min-scale-factor", "0",
           "--export-path", str(out)]
    subprocess.run(cmd, capture_output=True, env=dict(os.environ, RUST_LOG="warn"))
    dst = run_dir / "novel"
    dst.mkdir(exist_ok=True)
    for p in glob.glob(str(out / "**" / "*.png"), recursive=True):
        Image.open(p).convert("RGB").save(dst / (Path(p).stem + ".jpg"), quality=90)
    shutil.rmtree(out, ignore_errors=True)
    shutil.rmtree(nd, ignore_errors=True)


# ── commands ──
def cmd_prepare(a):
    """Run H-Spatial Studio's pipeline up to undistortion and freeze work/dataset as datasets/<set>."""
    root = Path(a.root); dst = root / "datasets" / a.set
    if (dst / "manifest.json").exists() and not a.force:
        sys.exit(f"{dst} already exists (use --force to rebuild — results made with the old poses are then not comparable)")
    sys.path.insert(0, str(Path(a.studio) / "app")); sys.path.insert(0, str(Path(a.studio) / "recon"))
    import pipeline  # noqa: E402

    class StopBeforeTrain(Exception):
        pass

    class PrepJob(pipeline.Job):
        def begin(self, key):
            if key == "train":
                raise StopBeforeTrain()
            super().begin(key)

    tmp = root / "datasets" / f"_{a.set}_work"
    if tmp.exists():
        shutil.rmtree(tmp)
    job = PrepJob(a.photos, str(tmp), preset="high")
    t0 = time.time()
    job._main()
    ds = tmp / "work" / "dataset"
    if not (ds / "sparse" / "0" / "images.bin").exists():
        sys.exit(f"prepare failed: {job.error}")
    log = (tmp / "log.txt").read_text(encoding="utf-8", errors="replace") if (tmp / "log.txt").exists() else ""
    exposure = ("밝기·색 보정을 켭니다" in log) or ("compensation on" in log)
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    shutil.move(str(ds / "images"), dst / "images")
    shutil.move(str(ds / "sparse"), dst / "sparse")
    cams = read_cameras(dst / "sparse" / "0" / "cameras.bin")
    man = dict(set=a.set, made=dt.datetime.now().isoformat(timespec="seconds"), photos=str(a.photos), studio_commit=_git(a.studio),
               prepare_s=round(time.time() - t0, 1), timing=job.timing, exposure=exposure,
               max_mp=round(max(c["w"] * c["h"] for c in cams.values()) / 1e6, 2),
               max_long=max(max(c["w"], c["h"]) for c in cams.values()), **manifest_of(dst))
    (dst / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
    shutil.copy(tmp / "log.txt", dst / "prepare_log.txt") if (tmp / "log.txt").exists() else None
    shutil.rmtree(tmp, ignore_errors=True)
    print(json.dumps({k: v for k, v in man.items() if k != "sparse"}, indent=1, ensure_ascii=False))


def _git(path) -> str:
    try:
        r = subprocess.run(["git", "-C", str(path), "describe", "--always", "--dirty", "--tags"], capture_output=True, text=True, timeout=10)
        return r.stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def cmd_run(a, extra):
    root = Path(a.root); ds = root / "datasets" / a.set
    man_p = ds / "manifest.json"
    if not man_p.exists():
        sys.exit(f"no dataset {ds} — run `prepare` first")
    man = json.loads(man_p.read_text(encoding="utf-8"))
    if not a.skip_check:
        now = manifest_of(ds)
        if now["sparse"] != man["sparse"] or now["image_list_sha"] != man["image_list_sha"]:
            sys.exit(f"{ds} changed since it was prepared (poses or image list) — results would not be comparable")
    P = dict(PROFILES[a.profile])
    steps = a.steps or P["steps"]
    brush = str(Path(a.brush).resolve())
    gpu_name, gpu_gb = gpu_info()
    train_mp = min(1.0, P["max_res"] / man["max_long"]) ** 2 * man["max_mp"]       # megapixels of the largest training image
    cap = a.max_splats or (auto_cap(train_mp, gpu_gb) if P["cap"] == "auto" else None)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    label = a.label or Path(brush).parent.name
    run_dir = root / "results" / a.set / f"{stamp}_{a.profile}_{re.sub(r'[^A-Za-z0-9._-]+', '-', label)}"
    train_dir = run_dir / "train"
    train_dir.mkdir(parents=True)
    every = max(steps // 10, 500)
    cmd = [brush, str(ds), "--total-train-iters", str(steps), "--sh-degree", str(P["sh"]), "--max-resolution", str(P["max_res"]),
           "--export-every", str(every), "--eval-every", str(steps), "--eval-split-every", "8", "--eval-save-to-disk",
           "--export-path", str(train_dir)]
    if cap:
        cmd += ["--max-splats", str(cap)]
    if man.get("exposure") and not a.no_exposure:
        cmd.append("--exposure-compensation")
    cmd += extra
    if sys.platform == "darwin":
        cmd = ["/usr/bin/time", "-l"] + cmd
    (run_dir / "cmd.txt").write_text(" ".join(f'"{c}"' if " " in c else c for c in cmd) + "\n", encoding="utf-8")
    print(f"[{a.set}/{a.profile}] {label}: {steps} steps, cap {cap or '-'}, exposure {'on' if '--exposure-compensation' in cmd else 'off'}")
    print("  " + str(run_dir))

    mem, seen, stop = {}, {}, threading.Event()
    t0 = time.time()
    with open(run_dir / "log.txt", "w", encoding="utf-8", errors="replace") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, RUST_LOG="warn"),
                                **({"creationflags": subprocess.CREATE_NO_WINDOW} if IS_WIN else {}))
        th = [threading.Thread(target=mem_sampler, args=(proc, mem, stop), daemon=True),
              threading.Thread(target=export_watch, args=(train_dir, seen, stop, t0), daemon=True)]
        for t in th:
            t.start()
        code = proc.wait()
    wall = time.time() - t0
    stop.set()
    for t in th:
        t.join(5)
    for f in train_dir.glob("export_*.ply"):                     # catch the last export the watcher may have missed
        m = re.match(r"export_(\d+)\.ply$", f.name)
        if m and int(m.group(1)) not in seen:
            seen[int(m.group(1))] = (f.stat().st_mtime - t0, f)
    logtxt = (run_dir / "log.txt").read_text(encoding="utf-8", errors="replace")
    mem_kind = "gpu_used" if sys.platform != "darwin" else "footprint"
    if sys.platform == "darwin":
        m = re.search(r"(\d+)\s+peak memory footprint", logtxt)
        if m:
            mem["peak"] = int(m.group(1)) / 1024 ** 3
    done = max(seen) if seen else 0
    # speed: steady-state seconds per step between the first and last export (load time and the final eval excluded)
    ks = sorted(seen)
    sps = (seen[ks[-1]][0] - seen[ks[0]][0]) / (ks[-1] - ks[0]) if len(ks) >= 2 else None
    final = seen[done][1] if done else None
    res = dict(date=stamp, set=a.set, profile=a.profile, label=label, engine=_engine_version(brush), engine_sha=sha256(Path(brush))[:12],
               machine=f"{platform.system()} {platform.machine()}", gpu=gpu_name, steps=steps, done_steps=done, exit_code=code,
               splats=ply_count(final) if final else 0, ply_mb=round(final.stat().st_size / 1e6, 1) if final else 0,
               wall_s=round(wall, 1), s_per_step=round(sps, 4) if sps else None,
               peak_mem_gb=round(mem["peak"], 2) if mem.get("peak") else None, mem_kind=mem_kind, cap=cap, extra=" ".join(extra),
               dataset=dict(images=man["images"], studio_commit=man.get("studio_commit"), made=man.get("made")),
               brush_git=_git(Path(brush).parent), folder=str(run_dir.relative_to(root)))
    if done < steps:
        res["note"] = f"stopped at {done}/{steps}"
    evals = sorted(train_dir.glob("eval_*"), key=lambda p: int(re.findall(r"\d+", p.name)[-1]))
    if evals:
        sc = score(evals[-1], ds / "images")
        res.update({k: v for k, v in sc.items() if k != "per_image"})
        (run_dir / "per_image.json").write_text(json.dumps(sc.get("per_image", []), indent=1), encoding="utf-8")
        if not a.keep_eval:
            shutil.rmtree(evals[-1], ignore_errors=True)
    if final and not a.no_novel and SETS.get(a.set, {}).get("novel"):
        render_novel(brush, ds, final, run_dir, SETS[a.set]["novel"], P["max_res"], P["sh"])
    if final and not a.keep_ply:
        final.unlink()
    (run_dir / "metrics.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    csv_p = root / "results.csv"
    new = not csv_p.exists()
    with open(csv_p, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(res)
    print(json.dumps({k: res.get(k) for k in ("done_steps", "splats", "ply_mb", "wall_s", "s_per_step", "peak_mem_gb", "psnr", "ssim", "psnr_colour", "note") if res.get(k) is not None}))


def _engine_version(brush) -> str:
    try:
        return subprocess.run([brush, "--version"], capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def cmd_compare(a):
    root = Path(a.root)
    rows = list(csv.DictReader(open(root / "results.csv", encoding="utf-8")))
    if a.set:
        rows = [r for r in rows if r["set"] == a.set]
    if a.labels:
        rows = [r for r in rows if r["label"] in a.labels]
    cols = ["set", "profile", "label", "date", "done_steps", "splats", "ply_mb", "s_per_step", "wall_s", "peak_mem_gb", "psnr", "ssim", "psnr_colour"]
    w = {c: max(len(c), *(len(str(r.get(c, ""))) for r in rows)) if rows else len(c) for c in cols}
    print("  ".join(c.ljust(w[c]) for c in cols))
    for r in rows:
        print("  ".join(str(r.get(c, "")).ljust(w[c]) for c in cols))
    if a.sheet and len(rows) >= 2:
        _novel_sheet(root, rows[-2:], Path(a.sheet))


def _novel_sheet(root: Path, rows, out: Path):
    """Side-by-side novel views of the last two listed runs (left = older)."""
    dirs = [root / r["folder"] / "novel" for r in rows]
    names = sorted(set(p.name for p in dirs[0].glob("*.jpg")) & set(p.name for p in dirs[1].glob("*.jpg")))
    if not names:
        print("no shared novel views"); return
    tiles = []
    for n in names:
        a, b = (Image.open(d / n).convert("RGB") for d in dirs)
        h = 360; a = a.resize((a.width * h // a.height, h)); b = b.resize((b.width * h // b.height, h))
        t = Image.new("RGB", (a.width + b.width + 8, h), (0, 0, 0)); t.paste(a, (0, 0)); t.paste(b, (a.width + 8, 0)); tiles.append(t)
    W = max(t.width for t in tiles); sheet = Image.new("RGB", (W, sum(t.height + 8 for t in tiles)), (0, 0, 0))
    y = 0
    for t in tiles:
        sheet.paste(t, (0, y)); y += t.height + 8
    sheet.save(out, quality=88)
    print(f"sheet: {out}  (left {rows[0]['label']} · right {rows[1]['label']})")


def main():
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        i = argv.index("--"); argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare"); p.add_argument("set"); p.add_argument("photos"); p.add_argument("--root", required=True)
    p.add_argument("--studio", required=True); p.add_argument("--force", action="store_true")
    r = sub.add_parser("run"); r.add_argument("set"); r.add_argument("--root", required=True); r.add_argument("--brush", required=True)
    r.add_argument("--profile", choices=list(PROFILES), default="quick"); r.add_argument("--label"); r.add_argument("--steps", type=int)
    r.add_argument("--max-splats", type=int); r.add_argument("--no-exposure", action="store_true"); r.add_argument("--no-novel", action="store_true")
    r.add_argument("--keep-ply", action="store_true"); r.add_argument("--keep-eval", action="store_true"); r.add_argument("--skip-check", action="store_true")
    c = sub.add_parser("compare"); c.add_argument("--root", required=True); c.add_argument("--set"); c.add_argument("--labels", nargs="*")
    c.add_argument("--sheet", help="write a side-by-side JPG of the novel views of the last two runs listed")
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        cmd_prepare(a)
    elif a.cmd == "run":
        cmd_run(a, extra)
    else:
        cmd_compare(a)


if __name__ == "__main__":
    main()
