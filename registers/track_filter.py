"""Drop tracks that are not boats on water (broadcast title cards, sponsor shots), label-free.

For every track in every shard of --dir, the frozen stock model + the label-free mask head (kinds.npz, w and b) give the
share of the crop called "boat" on three crops (first, middle, last). A real boat fills roughly 0.2-0.6 of its crop; a
full-screen graphic fills nearly all of it. Tracks whose median share is above --max-area are dropped.
Writes seg_XXXXXXXX.keep.npy (bool per crop) next to each shard; build_big_set.py and learn_mask.tracks_of honour it.
usage: track_filter.py --dir ../harvest_run/big/kingspoint --kinds ../harvest_run/kinds.npz [--max-area 0.72]
"""
import argparse, glob, os
import numpy as np, torch, torch.nn.functional as F


def keep_mask(track_ids: np.ndarray, area_of_track: dict, max_area: float) -> np.ndarray:
    """Bool per crop: False when the crop's track has a boat-area share above max_area."""
    return np.array([area_of_track[int(t)] <= max_area for t in track_ids], bool)


def load_keep(shard: str, n: int) -> np.ndarray:
    """The saved keep mask of a shard, or all True when none was written (or it is stale)."""
    p = shard.replace(".npz", ".keep.npy")
    if os.path.exists(p):
        k = np.load(p)
        if len(k) == n: return k
    return np.ones(n, bool)


def main() -> None:
    import pose_distill as pd
    from big_harvest import load_shard
    from long_align import toks, G
    from learn_mask import boat_prob
    from kind_eval import up
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--kinds", required=True); ap.add_argument("--max-area", type=float, default=0.72)
    a = ap.parse_args(); z = np.load(a.kinds); w = torch.from_numpy(z["w"]).cuda(); b = torch.from_numpy(z["b"]).cuda(); stock = pd.load_backbone("stock"); nd = nt = nc = ncd = 0
    for f in sorted(glob.glob(f"{a.dir}/seg_*.npz")):
        if os.path.exists(f.replace(".npz", ".keep.npy")): continue
        crops, keys, _, _ = load_shard(f); area = {}
        for t in np.unique(keys[:, 2]):
            i = np.nonzero(keys[:, 2] == t)[0]; j = i[[0, len(i)//2, -1]]
            with torch.no_grad(): P = boat_prob(F.normalize(toks(stock, np.stack([up(c) for c in crops[j]])), dim=-1), w, b).view(3, -1)
            area[int(t)] = float((P > 0.5).float().mean(1).median())
        k = keep_mask(keys[:, 2], area, a.max_area); np.save(f.replace(".npz", ".keep.npy"), k)
        nt += len(area); nd += sum(v > a.max_area for v in area.values()); nc += len(k); ncd += int((~k).sum())
    print(f"FILTER {a.dir}: dropped {nd} of {nt} tracks ({ncd} of {nc} crops) with boat-area share above {a.max_area}")


if __name__ == "__main__":
    main()
