"""Extract frames for harvest windows locally, so a remote GPU never needs
the 53 GB video.

ffmpeg decode is 1.1 s per window and CPU-only, while SAM 3 segmentation is
~65% of the window cost and the only part a faster GPU helps. Splitting them
lets the local RTX 3060 and a remote A100 work on different windows at once:
the transfer is ~2.4 MB of JPEG per window instead of a 53 GB file, and
`drivemount` does not work headlessly anyway.

The window start times are regenerated with the SAME seed and count the
harvest uses, so the batch lines up with the run's own numbering and shards
that already exist are skipped rather than redone.
"""
from __future__ import annotations

import argparse
import os
import random
import shutil
import subprocess
from pathlib import Path


def grab(video, t_sec, nfr, fps, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{t_sec:.3f}",
           "-i", str(video), "-frames:v", str(nfr), "-vf", f"fps={fps}",
           "-q:v", "3", str(out_dir / "f_%03d.jpg")]
    subprocess.run(cmd, check=False)
    return sorted(out_dir.glob("f_*.jpg"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--windows", type=int, default=500)
    ap.add_argument("--seed", type=int, default=23)
    ap.add_argument("--nfr", type=int, default=12)
    ap.add_argument("--fps", type=float, default=6.0)
    ap.add_argument("--from-sec", type=float, default=9000.0)
    ap.add_argument("--spread", action="store_true", default=True)
    ap.add_argument("--skip-shards", default="",
                    help="a harvest shards dir whose windows are already done")
    ap.add_argument("--take", type=int, default=40)
    ap.add_argument("--offset", type=int, default=250,
                    help="start this far down the window list, so the remote "
                         "batch and the local run do not collide")
    a = ap.parse_args()

    dur = float(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", a.video], capture_output=True,
        text=True).stdout.strip())
    rng = random.Random(a.seed)
    starts = sorted(rng.uniform(a.from_sec, max(dur - 30, a.from_sec + 10))
                    for _ in range(a.windows))
    if a.spread:
        rng.shuffle(starts)
    done = set()
    if a.skip_shards:
        done = {int(p.stem.split("_")[1])
                for p in Path(a.skip_shards).glob("w_*.pkl")}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    picked = 0
    for wi in range(a.offset, len(starts)):
        if picked >= a.take:
            break
        if wi in done:
            continue
        d = out / f"w{wi:05d}"
        if (d / "meta.txt").exists():
            continue
        fr = grab(a.video, starts[wi], a.nfr, a.fps, d)
        if len(fr) < max(3, a.nfr // 2):
            shutil.rmtree(d, ignore_errors=True)
            continue
        (d / "meta.txt").write_text(f"{wi}\n{starts[wi]:.3f}\n{a.fps}\n")
        picked += 1
        print(f"  w{wi:05d}  t={starts[wi]/60:7.1f}min  {len(fr)} frames",
              flush=True)
    total = sum(f.stat().st_size for f in out.rglob("*.jpg"))
    print(f"\n{picked} windows, {total/1e6:.1f} MB "
          f"({total/1e6/max(picked,1):.1f} MB per window)")


if __name__ == "__main__":
    main()
