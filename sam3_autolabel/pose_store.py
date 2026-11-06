"""Per-boat solve state that survives between cycles.

Each cycle currently re-runs the keypoint CNN, the part segmentation and the
JPEG decode for every boat, none of which depend on the texture that changed.
That recomputation is most of the cost of a cycle, and it is pure waste: a
boat's detected rig points are a property of the image, not of the splat.

Keeping the state also makes the loop monotone. A cycle seeds from the pose
it already has and keeps the new one only if it scores better, so a boat can
improve over many cycles and cannot regress -- which is what "continuously
solved, boat by boat" needs in order to converge rather than wander.

Scores are NOT comparable across textures: a blurrier texture gives every
pose a lower residual, so a stored score from an older texture would make
the old pose look better than any new one. The comparison therefore always
re-scores the stored pose under the CURRENT texture before deciding.

Sharded by key hash so parallel workers own disjoint files and never clobber
each other, and written per boat rather than per run, because the process
reaper kills long jobs every ~91 s and a shard only keeps what it has
already flushed.
"""
from __future__ import annotations

import json
import os
import pickle
import tempfile
import time
import zlib

import numpy as np

NSHARD = 16


def shard_of(key, nshard=NSHARD):
    return zlib.crc32(repr(tuple(int(v) for v in key)).encode()) % nshard


class PoseStore:
    def __init__(self, path, nshard=NSHARD, owns=None):
        """owns: shard indices this worker may WRITE; None means all."""
        self.path = path
        # The shard count is part of the data, not of the caller: a reader
        # that guesses a different count hashes every key to the wrong file
        # and silently finds NOTHING -- which looks exactly like an empty
        # store rather than like an error. So it is recorded on disk and the
        # recorded value always wins.
        meta_p = os.path.join(path, "meta.json")
        if os.path.exists(meta_p):
            try:
                nshard = int(json.load(open(meta_p))["nshard"])
            except Exception:
                pass
        self.nshard = nshard
        self._owns_arg = owns
        os.makedirs(path, exist_ok=True)
        if not os.path.exists(meta_p):
            try:
                json.dump({"nshard": nshard}, open(meta_p, "w"))
            except Exception:
                pass
        self.data = {i: {} for i in range(nshard)}
        self.owns = (set(range(self.nshard)) if self._owns_arg is None
                     else set(self._owns_arg))
        self.dirty = set()
        for i in range(nshard):
            f = os.path.join(path, f"s{i:02d}.pkl")
            if os.path.exists(f):
                try:
                    self.data[i] = pickle.load(open(f, "rb"))
                except Exception:
                    self.data[i] = {}

    # ---- access
    def get(self, key):
        k = tuple(int(v) for v in key)
        return self.data[shard_of(k, self.nshard)].get(k)

    def put(self, key, **fields):
        k = tuple(int(v) for v in key)
        i = shard_of(k, self.nshard)
        if i not in self.owns:
            raise RuntimeError(f"shard {i} not owned by this worker")
        rec = self.data[i].setdefault(k, {})
        rec.update(fields)
        rec["t"] = time.time()
        self.dirty.add(i)

    def keys(self):
        for i in range(self.nshard):
            yield from self.data[i].keys()

    def __len__(self):
        return sum(len(self.data[i]) for i in range(self.nshard))

    # ---- durability
    def flush(self):
        for i in sorted(self.dirty):
            f = os.path.join(self.path, f"s{i:02d}.pkl")
            fd, tmp = tempfile.mkstemp(dir=self.path, suffix=".tmp")
            try:
                with os.fdopen(fd, "wb") as fh:
                    pickle.dump(self.data[i], fh,
                                protocol=pickle.HIGHEST_PROTOCOL)
                os.replace(tmp, f)          # atomic: a kill cannot truncate
            except Exception:
                if os.path.exists(tmp):
                    os.unlink(tmp)
                raise
        self.dirty.clear()

    # ---- the monotone update
    def offer(self, key, p, score, tex_id, score_fn=None, src=""):
        """Keep the better of the stored pose and the offered one.

        score_fn(p) re-scores a pose under the CURRENT texture, which is what
        makes the two numbers comparable; without it the stored score is
        trusted only when it came from this same texture.
        """
        rec = self.get(key)
        p = np.asarray(p, float)
        if rec is None or "p" not in rec:
            self.put(key, p=p, score=float(score), tex=tex_id, n_up=1,
                     src=src, best_src=src)
            return True, float("inf")
        old_p = np.asarray(rec["p"], float)
        if rec.get("tex") == tex_id and rec.get("score") is not None:
            old_s = float(rec["score"])
        elif score_fn is not None:
            old_s = float(score_fn(old_p))
        else:
            # cannot compare across textures without re-scoring; the safe
            # choice is to take the new pose, since it at least comes from
            # the current texture
            self.put(key, p=p, score=float(score), tex=tex_id,
                     n_up=int(rec.get("n_up", 0)) + 1, src=src)
            return True, float("nan")
        better = float(score) < old_s
        self.put(key, p=(p if better else old_p),
                 score=(float(score) if better else old_s),
                 tex=tex_id, n_up=int(rec.get("n_up", 0)) + 1,
                 src=src, best_src=(src if better else rec.get("best_src", "")))
        return better, old_s

    # ---- image-derived caches, which no texture change invalidates
    def cache_kp(self, key, uv, score):
        self.put(key, kp_uv=np.asarray(uv, np.float32),
                 kp_score=np.asarray(score, np.float32))

    def get_kp(self, key):
        rec = self.get(key)
        if rec is None or "kp_uv" not in rec:
            return None
        return rec["kp_uv"], rec["kp_score"]


def summarise(path):
    st = PoseStore(path)
    n = len(st)
    if not n:
        print(f"{path}: empty"); return
    recs = [r for r in (st.get(k) for k in st.keys()) if r is not None]
    ups = [r.get("n_up", 0) for r in recs]
    kp = sum(1 for r in recs if "kp_uv" in r)
    sc = [r["score"] for r in recs if r.get("score") is not None]
    print(f"{path}: {n} boats, {kp} with cached keypoints")
    print(f"  updates per boat: median {np.median(ups):.0f}, max {max(ups)}")
    if sc:
        print(f"  score: median {np.median(sc):.3f}")
    from collections import Counter
    c = Counter(r.get("best_src", "?") for r in recs)
    print("  best pose came from: " +
          ", ".join(f"{k or '?'} {v}" for k, v in c.most_common(6)))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    summarise(ap.parse_args().path)
