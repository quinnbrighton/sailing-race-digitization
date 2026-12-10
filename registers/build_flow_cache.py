"""Build ibot_boats.py's flow cache in parallel, in a separate process from training (DIS in the trainer's parent
process deadlocks its DataLoader workers). Same format: FLOW[h] = (flow A->B, flow B->A) float16 (pairs, 2, 224, 224, 2)
for every adjacent crop pair of every track, plus <cache>_pairs.npy listing the pairs in cache order.
usage: build_flow_cache.py --crops X.npy --keys K.pkl --out flow_cache.npy [--workers 12]"""
import argparse, collections, pickle
from multiprocessing import Pool
import numpy as np, cv2

R = 224


def adjacent_pairs(keys: list) -> list:
    """keys[i] = (window, frame, object). A track is (window, object) ordered by frame; return its consecutive pairs."""
    by = collections.defaultdict(list)
    for i, k in enumerate(keys): by[(k[0], k[2])].append(i)
    return [(t[q], t[q + 1]) for t in (sorted(v, key=lambda q: keys[q][1]) for v in by.values() if len(v) > 1) for q in range(len(t) - 1)]


def _work(job: tuple) -> int:
    crops, out, lo, hi, pairs = job; cv2.setNumThreads(1)
    X = np.load(crops, mmap_mode="r"); O = np.load(out, mmap_mode="r+"); dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    for h in range(lo, hi):
        i, j = pairs[h]; ga = cv2.cvtColor(np.ascontiguousarray(X[i]), cv2.COLOR_BGR2GRAY); gb = cv2.cvtColor(np.ascontiguousarray(X[j]), cv2.COLOR_BGR2GRAY)
        O[h, 0] = dis.calc(ga, gb, None); O[h, 1] = dis.calc(gb, ga, None)
    O.flush(); return hi - lo


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--crops", required=True); ap.add_argument("--keys", required=True); ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args(); pairs = adjacent_pairs(pickle.load(open(a.keys, "rb")))
    O = np.lib.format.open_memmap(a.out, mode="w+", dtype=np.float16, shape=(len(pairs), 2, R, R, 2)); del O
    step = 500; jobs = [(a.crops, a.out, lo, min(lo + step, len(pairs)), pairs) for lo in range(0, len(pairs), step)]; done = 0
    with Pool(a.workers) as pool:
        for n in pool.imap_unordered(_work, jobs):
            done += n
            if done % 5000 < step: print(f"flow cache {done}/{len(pairs)}", flush=True)
    np.save(a.out.replace(".npy", "_pairs.npy"), np.array(pairs, np.int64)); print(f"FLOW DONE {len(pairs)} pairs", flush=True)


if __name__ == "__main__":
    main()
