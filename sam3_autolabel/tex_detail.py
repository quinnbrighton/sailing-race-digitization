"""How much real detail a texture holds, measured ON the mesh surface.

Differencing the texel array in storage order is not a measure of anything:
neighbouring entries in that array are not necessarily neighbouring points on
the boat. Detail has to be measured between texels that are actually adjacent
in 3D, which means building the neighbour graph from the texel positions.

Reported separately for the sail and the hull, because the hull is smooth
white and looks much the same however blurred the texture is -- averaging the
two lets hull area dilute the only region where detail lives.
"""
from __future__ import annotations

import argparse
import pickle

import cv2
import numpy as np
from scipy.spatial import cKDTree

import fit_mesh_to_mask as FM
import splat_mesh as SP


def detail(T, cls="cfj", k=7):
    TF, TL = T["TF"], T["TL"]
    tex = T["tex"].astype(np.float32)
    cov = T["seen"] > 0
    gi = T["gi"]
    pos = (FM.V0[TF] * TL[:, :, None]).sum(1)
    idx = np.where(cov)[0]
    tr = cKDTree(pos[idx])
    dd, nn = tr.query(pos[idx], k=k)
    lab = cv2.cvtColor(tex[idx][None].astype(np.uint8), cv2.COLOR_BGR2LAB)[0]
    L = lab[:, 0].astype(float)
    # lightness change per metre between genuinely adjacent texels
    g = (np.abs(L[nn[:, 1:]] - L[:, None]) / np.maximum(dd[:, 1:], 1e-3)).mean(1)
    sail = np.isin(gi[idx], [SP.GROUPS.index("mainsail"),
                             SP.GROUPS.index("jib")])
    hull = gi[idx] == SP.GROUPS.index("hull")
    return (float(np.percentile(g[sail], 90)) if sail.any() else float("nan"),
            float(np.percentile(g[hull], 90)) if hull.any() else float("nan"),
            int(cov.sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tex", action="append", required=True)
    ap.add_argument("--cls", default="cfj")
    a = ap.parse_args()
    FM.set_class(a.cls)
    print(f"{'texture':28s} {'boats':>6s} {'sail detail':>12s} "
          f"{'hull detail':>12s}")
    for spec in a.tex:
        nm, path = spec.split("=", 1)
        T = pickle.load(open(path, "rb"))
        s, h, n = detail(T, a.cls)
        print(f"{nm:28s} {T.get('n', 0):6d} {s:12.1f} {h:12.1f}")


if __name__ == "__main__":
    main()
