"""Overnight harvest: random windows across the whole race video -> fits.

Design decisions and why:

WINDOWS, NOT RANDOM FRAMES. SAM 3's video mode propagates through contiguous
frames; that is what gives per-object tracking and makes it ~18x cheaper than
re-propagating per frame. Isolated frames would lose both. Random windows
spread over 5.2 hours also give far better heading diversity than one leg.

COMPACT STORAGE. The existing caches are 440 KB/boat (float32 heatmaps), so
10k boats would be 4.4 GB on a disk with 11 GB free. Crops go to JPEG and
heatmaps to uint8: ~100 KB/boat, ~1 GB for 10k. Full-frame heatmaps are not
stored at all -- at 8 MB each they would be ~40 GB and are reconstructible.

HELD-OUT FRAMES ARE TAGGED, NOT DROPPED. The user has explicitly allowed
training on material resembling the test set, asking only that it be flagged.
Every record carries `near_heldout`, set by the same NCC>=0.92 test
extract_clips.py uses against the 620 held-out frames plus the 60-frame pool
eval set. Nothing is discarded; the flag lets a later evaluation exclude
tainted samples without re-running the harvest.

RESUMABLE. One shard per window, so a crash or a full disk costs one window.
"""
from __future__ import annotations

import argparse, json, os, pickle, random, shutil, subprocess, sys, time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sam3_label as S, part_seg as PS, mask_keypoints as MK, seed_pose as SP
import fit_mesh_to_mask as FM


def thumb(img, n=32):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    t = cv2.resize(g, (n, n)).astype(np.float32).reshape(-1)
    t -= t.mean()
    s = np.linalg.norm(t)
    return t / s if s > 1e-6 else t


def load_guard(paths, n=32):
    """Normalised thumbnails of every guarded frame, for the NCC test."""
    K = []
    for p in paths:
        im = cv2.imread(str(p))
        if im is not None:
            K.append(thumb(im, n))
    return np.stack(K) if K else np.zeros((0, n * n), np.float32)


def grab(video, t_sec, nfr, fps, out_dir):
    """Decode nfr frames starting at t_sec. -ss before -i for a fast seek."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in out_dir.glob("*.jpg"):
        f.unlink()
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{t_sec:.2f}", "-i", str(video),
           "-frames:v", str(nfr), "-vf", f"fps={fps}", "-q:v", "3",
           str(out_dir / "f_%04d.jpg")]
    subprocess.run(cmd, check=False, timeout=180)
    return sorted(out_dir.glob("*.jpg"))


def pack(a):
    """uint8 view of a 0..1 float field."""
    return (np.clip(a, 0, 1) * 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--windows", type=int, default=320)
    ap.add_argument("--nfr", type=int, default=24)
    ap.add_argument("--fps", type=float, default=6.0)
    ap.add_argument("--stride", type=int, default=3, help="frames per window actually solved")
    ap.add_argument("--target", type=int, default=10000, help="stop after this many boats")
    ap.add_argument("--max-per-window", type=int, default=25,
                    help="cap boats FITTED per window. Measured: SAM 3 costs "
                         "~50 s for a 6-frame window but a crowded window "
                         "yields 80+ boats, and fitting is ~0.55 s each -- "
                         "the fitting, not the model, is what overran the "
                         "~91 s this machine allows a process to live.")
    ap.add_argument("--no-person", action="store_true",
                    help="skip the 'person' prompt (~13 s of every ~91 s "
                         "life). Crew then count as hull evidence instead of "
                         "being ignored -- a real but small quality cost, "
                         "worth it to make a window FIT the budget at all.")
    ap.add_argument("--min-free-gb", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frames-root", default="",
                    help="read pre-extracted frames from <root>/wNNNNN/ "
                         "instead of decoding the video. Lets a remote GPU "
                         "do the SAM 3 work without the 53 GB file: ffmpeg "
                         "is CPU-only and 1 s per window, SAM 3 is ~65%% of "
                         "the cost and the only part a faster GPU helps.")
    a = ap.parse_args()

    out = Path(a.out); (out / "shards").mkdir(parents=True, exist_ok=True)
    work = out / "work"
    if a.frames_root:
        dur = 0.0
        print(f"frames mode: {a.frames_root}", flush=True)
    else:
        dur = float(subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", a.video], capture_output=True,
            text=True).stdout.strip())
        print(f"video {dur/60:.1f} min", flush=True)

    root = Path("/path/to/workspace")
    guard_paths = sorted((root / "fastloop/cycle/eval_pool/frames").glob("*.jpg"))
    gp2 = root / "fastloop/cycle/heldout"
    if gp2.exists():
        guard_paths += sorted(gp2.glob("*.jpg"))
    K = load_guard(guard_paths)
    print(f"guard set: {len(K)} frames (tagged, NOT excluded -- user authorised)", flush=True)

    cfg = __import__("transformers").Sam3VideoConfig.from_pretrained("facebook/sam3")
    cfg.score_threshold_detection = 0.30
    cfg.new_det_thresh = 0.45
    from transformers import Sam3VideoModel, Sam3VideoProcessor
    sam = Sam3VideoModel.from_pretrained("facebook/sam3", config=cfg,
                                         dtype=torch.bfloat16, device_map="auto").eval()
    proc = Sam3VideoProcessor.from_pretrained("facebook/sam3")

    FRAME_DIRS = {}
    if a.frames_root:
        for d in sorted(Path(a.frames_root).glob("w*")):
            m = d / "meta.txt"
            if not m.exists():
                continue
            parts = m.read_text().split()
            FRAME_DIRS[int(parts[0])] = (d, float(parts[1]))
        print(f"  {len(FRAME_DIRS)} pre-extracted windows", flush=True)
    rng = random.Random(a.seed)
    # Sample the LATE part of the race: the first run covered 0-124 min of
    # 312 and its headings clustered in three bins, because the fleet shows
    # this camera only a few aspects on those legs. The unsampled 188 minutes
    # are different legs and likely different aspects.
    lo = float(os.environ.get("HARVEST_FROM", 5))
    starts = sorted(rng.uniform(lo, max(dur - 30, lo + 10)) for _ in range(a.windows))
    if os.environ.get("HARVEST_SPREAD"):
        # Sorted order means the run works through the video chronologically,
        # so a few hours of harvesting covers one slice of one leg. The whole
        # reason to sample the late half is heading diversity, and headings
        # change leg by leg over hours -- so interleave instead, and whenever
        # the run is stopped it has sampled the WHOLE range thinly rather
        # than one part densely. Costs some ffmpeg seek time; buys coverage.
        rng.shuffle(starts)
    done = {int(p.stem.split("_")[1]) for p in (out / "shards").glob("w_*.pkl")}
    # Attempt counter. Resume always restarts at the first unfinished window,
    # so ONE window that cannot finish inside the time this machine allows a
    # process to live would block every window behind it for the rest of the
    # night. After MAX_TRIES it is written off as an empty shard and skipped.
    MAX_TRIES = 3
    tries_path = out / "attempts.json"
    tries = json.loads(tries_path.read_text()) if tries_path.exists() else {}
    total = sum(len(pickle.load(open(p, "rb"))) for p in (out / "shards").glob("w_*.pkl"))
    print(f"resuming: {len(done)} windows done, {total} boats", flush=True)

    t_start = time.time()
    # In frames mode the window list comes from what was shipped, and each
    # directory carries its own index and start time, so the remote run does
    # not have to reproduce the sampling to agree with the local one.
    work_list = (sorted((wi, t) for wi, (_d, t) in FRAME_DIRS.items())
                 if a.frames_root else list(enumerate(starts)))
    for wi, t0 in work_list:
        if wi in done:
            continue
        k = str(wi)
        if tries.get(k, 0) >= MAX_TRIES:
            print(f"w{wi:05d} SKIPPED after {MAX_TRIES} failed attempts", flush=True)
            pickle.dump([], open(out / "shards" / f"w_{wi:05d}.pkl", "wb"))
            continue
        # Record the attempt BEFORE the work, so a window killed mid-flight
        # still counts -- otherwise the counter never advances.
        tries[k] = tries.get(k, 0) + 1
        tries_path.write_text(json.dumps(tries))
        if total >= a.target:
            print(f"target {a.target} reached", flush=True); break
        free = shutil.disk_usage(out).free / 1e9
        if free < a.min_free_gb:
            print(f"STOPPING: only {free:.1f} GB free", flush=True); break
        try:
            tw = time.time()
            def lap(msg):
                print(f"    [{time.time()-tw:5.1f}s] {msg}", flush=True)
            if a.frames_root:
                d, _t = FRAME_DIRS[wi]
                fr = sorted(d.glob("f_*.jpg"))
                lap(f"loaded {len(fr)} frames")
            else:
                fr = grab(a.video, t0, a.nfr, a.fps, work)
                lap(f"ffmpeg {len(fr)} frames")
            # Relative to the requested window, NOT a fixed 8: this was
            # written when --nfr was 24, so shrinking the window to 6 frames
            # silently skipped EVERY window and the run exited cleanly having
            # harvested nothing.
            if len(fr) < max(3, a.nfr // 2):
                continue
            vid = S._frames_as_arrays(fr)
            sel = list(range(1, len(fr) - 1, a.stride))
            lap("frames->arrays")
            objs = PS.objects_all(sam, proc, vid, "sailboat", frames=sel); S._free("cuda")
            lap(f"prompt sailboat ({sum(len(v) for v in objs.values())} inst)")
            if not objs:
                (out / "shards" / f"w_{wi:05d}.pkl").write_bytes(pickle.dumps([]))
                continue
            heats = {}
            prompts = ("hull", "sail") if a.no_person else ("hull", "sail", "person")
            for pr in prompts:
                heats[pr] = PS.heat_all(sam, proc, vid, pr, frames=sel); S._free("cuda")
                lap(f"prompt {pr}")

            def full(h, shape):
                return cv2.resize(h.astype(np.float32), (shape[1], shape[0]),
                                  interpolation=cv2.INTER_CUBIC).clip(0, 1)

            recs = []
            budget = a.max_per_window
            for fi in sel:
                if len(recs) >= budget:
                    break
                if fi not in objs:
                    continue
                img = cv2.imread(str(fr[fi]))
                if img is None:
                    continue
                H, W = img.shape[:2]
                tg = thumb(img)
                near = bool(len(K) and float((K @ tg).max()) >= 0.92)
                z = np.zeros((H, W), np.float32)
                Hh = full(heats["hull"][fi], (H, W)) if fi in heats["hull"] else z
                Ss = full(heats["sail"][fi], (H, W)) if fi in heats["sail"] else z
                Pp = (full(heats["person"][fi], (H, W))
                      if ("person" in heats and fi in heats["person"]) else z)
                masks = {o: (full(p, (H, W)) > 0.5) for o, p in objs[fi].items()}
                # Union ONCE per frame. Rebuilding "every other object" inside
                # the per-object loop was O(n^2) over full-resolution masks --
                # ~400 full-frame ORs on a 20-boat frame, which is what made a
                # window overrun the time this machine allows a process.
                union = np.zeros((H, W), bool)
                for om in masks.values():
                    union |= om
                for oid, mf in masks.items():
                    if len(recs) >= budget:
                        break
                    n, lab, st, _ = cv2.connectedComponentsWithStats(mf.astype(np.uint8), 8)
                    if n < 2:
                        continue
                    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
                    x, y, w, hgt = st[i, :4]
                    if st[i, cv2.CC_STAT_AREA] < 1500 or w < 40 or hgt < 40:
                        continue
                    this = (lab == i)
                    oth = union & ~masks[oid]        # O(1) per object now
                    pad = 12
                    x0, y0 = max(x - pad, 0), max(y - pad, 0)
                    x1, y1 = min(x + w + pad, W), min(y + hgt + pad, H)
                    sl = (slice(y0, y1), slice(x0, x1))
                    keep = this[sl] & ~oth[sl]
                    b = dict(frame=fi, obj=int(oid), box=(x0, y0, x1, y1),
                             img=img[sl].copy(), boat=keep, others=oth[sl].copy(),
                             hull=np.where(keep, Hh[sl], 0.0),
                             sail=np.where(keep, Ss[sl], 0.0),
                             person=np.where(keep, Pp[sl], 0.0))
                    # --- fit immediately, keep only compact results ---
                    seg = PS.segment_boat(b["boat"], b["hull"], b["sail"], b["person"])
                    oh, os_, ig = (seg["label"] == 0), (seg["label"] == 1), seg["ignore"]
                    if oh.sum() < 60 or os_.sum() < 60:
                        continue
                    kp = MK.keypoints(b["boat"])
                    if kp is None:
                        continue
                    p0 = SP.seed(kp)
                    if p0 is None:
                        continue
                    best = None
                    for dy in (0.0, np.pi):
                        q = p0.copy(); q[0] += dy
                        pp, sc = FM.fit_seeded(b["boat"], q, obs_hull=oh, obs_sail=os_,
                                               obs_any=b["boat"], ignore=ig)
                        if best is None or sc > best[1]:
                            best = (pp, sc)
                    p, sc = best
                    prs = FM.silhouette_parts(p, b["boat"].shape, exact=True, split=True)
                    sil = FM.silhouette(p, b["boat"].shape, exact=True)
                    okj, bufj = cv2.imencode(".jpg", b["img"], [cv2.IMWRITE_JPEG_QUALITY, 88])
                    recs.append(dict(
                        t=t0, win=wi, frame=fi, obj=int(oid), box=(x0, y0, x1, y1),
                        near_heldout=near,
                        jpg=bufj.tobytes(),
                        boat=np.packbits(b["boat"]), shape=b["boat"].shape,
                        ign=np.packbits(ig),
                        hull_u8=pack(b["hull"]), sail_u8=pack(b["sail"]),
                        p=p.astype(np.float32), score=float(sc),
                        iou=float(FM.iou(sil, b["boat"], ig)),
                        hull_iou=float(FM.iou(prs["hull"], oh, ig)),
                        sail_iou=float(FM.iou(prs["sail"], os_, ig)),
                        yaw=float(np.degrees(p[0]) % 360)))
            lap(f"fitted {len(recs)} boats")
            pickle.dump(recs, open(out / "shards" / f"w_{wi:05d}.pkl", "wb"))
            total += len(recs)
            el = time.time() - t_start
            print(f"w{wi:05d} t={t0/60:6.1f}min  +{len(recs):3d} boats  total {total:6d}  "
                  f"{el/60:5.1f}min  free {free:.1f}GB", flush=True)
        except Exception as e:                       # one bad window must not end the night
            print(f"w{wi:05d} FAILED: {type(e).__name__}: {e}", flush=True)
            continue
    print(f"\nDONE: {total} boats in {(time.time()-t_start)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
