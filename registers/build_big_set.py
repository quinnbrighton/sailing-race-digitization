"""Assemble big_harvest.py shards into the trainer's format, with a held-out split BY TIME.

Writes OUT/crops224.npy (N,224,224,3 BGR), crops224_keys.pkl [(window, frame, object)], crops224_src.npy (source id,
source frame), heldout.npy (crop indices never to train on), sources.json. window = source*100000 + segment, so a track
is (window, object) and never spans two segments or two videos. Held out = the last --holdout fraction of each
source's segments (whole stretches of video, so no track is split between train and test).
Filter: upright boxes only (height >= --aspect x width), which drops motorboats and RIBs.
usage: build_big_set.py --src ../harvest_run/big --out ../harvest_run/bigset
"""
import argparse, glob, json, os, pickle
from track_filter import load_keep
import numpy as np
from big_harvest import load_shard, R


def split_segments(seg_ids: list, holdout: float) -> set:
    """The last `holdout` fraction of a source's segments (at least one when there are >= 4)."""
    s = sorted(set(seg_ids)); n = int(round(len(s)*holdout))
    if n == 0 and len(s) >= 4: n = 1
    return set(s[len(s) - n:]) if n else set()


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--aspect", type=float, default=1.2); ap.add_argument("--holdout", type=float, default=0.12)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); srcs = sorted(d for d in os.listdir(a.src) if glob.glob(f"{a.src}/{d}/seg_*.npz"))
    meta = []; total = 0
    for si, name in enumerate(srcs):                                   # first pass: count, so the big array is written once
        for f in sorted(glob.glob(f"{a.src}/{name}/seg_*.npz")):
            z = np.load(f); box = z["box"]; ok = (box[:, 3] - box[:, 1]) >= a.aspect*(box[:, 2] - box[:, 0]) if len(box) else np.zeros(0, bool); ok = ok & load_keep(f, len(box))
            meta.append((si, f, ok)); total += int(ok.sum())
    X = np.lib.format.open_memmap(f"{a.out}/crops224.npy", mode="w+", dtype=np.uint8, shape=(total, R, R, 3))
    keys = []; src = np.zeros((total, 2), np.int64); n = 0; segs = {si: [] for si in range(len(srcs))}
    for si, f, ok in meta:
        if not ok.any(): continue
        crops, k, box, fr = load_shard(f); m = int(ok.sum()); X[n:n + m] = crops[ok]
        for (seg, samp, tr), fr_ in zip(k[ok], fr[ok]): keys.append((si*100000 + int(seg), int(samp), int(tr))); src[len(keys) - 1] = (si, int(fr_))
        segs[si] += [int(s) for s in k[ok][:, 0]]; n += m
    X.flush(); held_w = set()
    for si in segs: held_w |= {si*100000 + s for s in split_segments(segs[si], a.holdout)}
    held = np.array([i for i, k in enumerate(keys) if k[0] in held_w], np.int64)
    pickle.dump(keys, open(f"{a.out}/crops224_keys.pkl", "wb")); np.save(f"{a.out}/crops224_src.npy", src); np.save(f"{a.out}/heldout.npy", held)
    tr = {}
    for i, k in enumerate(keys): tr.setdefault((k[0], k[2]), []).append(i)
    per = {name: int((src[:, 0] == si).sum()) for si, name in enumerate(srcs)}
    json.dump({"sources": srcs, "crops": per, "total": total, "tracks": len(tr), "heldout_crops": int(len(held))}, open(f"{a.out}/sources.json", "w"), indent=1)
    L = np.array([len(v) for v in tr.values()])
    print(f"{total} crops in {len(tr)} tracks (median {np.median(L):.0f} crops per track, max {L.max()}); held out {len(held)} crops in {len(held_w)} segments")
    for name, c in per.items(): print(f"  {name}: {c}")


if __name__ == "__main__":
    main()
