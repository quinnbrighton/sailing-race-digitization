"""Build per-pixel canonical-surface labels from human-approved mesh fits.

Each approved fit says where a known 4.2 m one-design boat sits in the image.
Rasterising the posed mesh with a z-buffer therefore labels every boat pixel
with the point on the CANONICAL hull it came from -- dense supervision for
free, from a handful of human yes/no decisions.

The target is the unposed mesh position, so the same physical point on the
boat carries the same label at any pose or trim. A network trained on this
predicts, for each pixel, where on the boat it is -- which gives pose by PnP
and resolves bow/stern directly, instead of matching a symmetric silhouette.

Rejected fits are NOT negatives. Some are merely iffy, so they are simply
left out rather than used as contrary evidence.
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np

import fit_mesh_to_mask as FM
import keypoints as KP

# A keypoint counts as visible when the surface rendered at its pixel is the
# keypoint itself rather than something in front of it. Compared in canonical
# space, so the tolerance is a distance ON THE BOAT: 0.30 m is wide enough to
# survive rasterisation jitter on a 34-px hull and tight enough to catch a
# clew hidden behind the mainsail.
KP_TOL = 0.30

# Canonical extent, for normalising targets into roughly [-1, 1].
CANON_SCALE = np.array([2.6, 1.2, 3.2], np.float32)
CANON_MID = np.array([0.85, 0.0, 2.3], np.float32)


def rasterise_canonical(p, hw,
                        groups=("hull", "mast", "mainsail", "jib", "rudder")):
    """Z-buffered rasterisation returning per-pixel canonical coordinates.

    Returns (canon HxWx3 float32 with NaN where empty, mask HxW bool,
             part HxW int8 with -1 empty and the group index otherwise).
    """
    h, w = hw
    u, v, depth, Vc = FM.project_full(p)
    zbuf = np.full((h, w), np.inf, np.float32)
    canon = np.full((h, w, 3), np.nan, np.float32)
    part = np.full((h, w), -1, np.int8)
    for gi, key in enumerate(groups):
        lo, hi = FM.G[key]
        faces = FM.F[(FM.F[:, 0] >= lo) & (FM.F[:, 0] < hi)]
        for f in faces:
            x = u[f]
            y = v[f]
            x0 = max(int(np.floor(x.min())), 0)
            x1 = min(int(np.ceil(x.max())) + 1, w)
            y0 = max(int(np.floor(y.min())), 0)
            y1 = min(int(np.ceil(y.max())) + 1, h)
            if x1 <= x0 or y1 <= y0:
                continue
            # Barycentric coordinates over the triangle's bounding box.
            d = ((y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2]))
            if abs(d) < 1e-9:
                continue
            gx, gy = np.meshgrid(np.arange(x0, x1) + 0.5,
                                 np.arange(y0, y1) + 0.5)
            l0 = ((y[1] - y[2]) * (gx - x[2]) + (x[2] - x[1]) * (gy - y[2])) / d
            l1 = ((y[2] - y[0]) * (gx - x[2]) + (x[0] - x[2]) * (gy - y[2])) / d
            l2 = 1.0 - l0 - l1
            inside = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6)
            if not inside.any():
                continue
            z = l0 * depth[f[0]] + l1 * depth[f[1]] + l2 * depth[f[2]]
            sub = zbuf[y0:y1, x0:x1]
            win = inside & (z < sub)
            if not win.any():
                continue
            sub[win] = z[win]
            cc = (l0[..., None] * Vc[f[0]] + l1[..., None] * Vc[f[1]]
                  + l2[..., None] * Vc[f[2]])
            canon[y0:y1, x0:x1][win] = cc[win]
            part[y0:y1, x0:x1][win] = gi
    return canon, np.isfinite(canon).all(2), part


# Region tokens. Defined DETERMINISTICALLY from canonical coordinates, so a
# region means the same patch of boat in every frame with no clustering to
# drift. The hull is banded finest along its length because fore-aft is the
# quantity the regression head fails to resolve: a softmax over bands forces
# the network to commit to bow or stern instead of hedging toward the mean.
# Region bins are FRACTIONS of the boat, not absolute metres. Two classes
# race in this fleet -- a 4.186 m Club/Z420 and a 3.962 m Club Flying Junior
# -- and absolute bands would slice them at different places along the hull,
# so "region 3" would mean a different part of the boat on each. Fractions
# keep the tokens comparable between the two networks.
HULL_F = [0.0, 0.20, 0.40, 0.60, 0.80, 1.0]          # 5 bands, bow -> stern
MAIN_F = [0.0, 0.33, 0.62, 1.0]                      # 3 panels, foot -> head
JIB_F = [0.0, 0.40, 1.0]                             # 2 panels

# Filled by set_class(); the defaults are the 420 so existing callers that
# never set a class behave exactly as before.
HULL_X = [-1.26, -0.42, 0.42, 1.26, 2.10, 2.93]
MAIN_Z = [0.0, 2.2, 3.9, 7.0]
JIB_Z = [0.0, 2.0, 7.0]


_CLS = "c420"


def _recompute():
    set_class(_CLS)


LUFF_A = None
LUFF_D = None
MAST_Z = [0.0, 1.0, 2.0, 3.0]


def set_class(cls):
    """Re-derive the region bands from the mesh of `cls`."""
    global HULL_X, MAIN_Z, JIB_Z, _CLS, LUFF_A, LUFF_D, MAST_Z
    _CLS = cls
    import build_boat_mesh as BM
    import fit_mesh_to_mask as FM
    FM.set_class(cls)
    V, G = FM.V0, FM.G
    hv = V[G["hull"][0]:G["hull"][1]]
    x0, x1 = float(hv[:, 0].min()), float(hv[:, 0].max())
    HULL_X = [x0 + f * (x1 - x0) for f in HULL_F]
    mv = V[G["mainsail"][0]:G["mainsail"][1]]
    z0, z1 = float(mv[:, 2].min()), float(mv[:, 2].max())
    MAIN_Z = [z0 + f * (z1 - z0) for f in MAIN_F]
    MAIN_Z[-1] = z1 + 1.0                              # open top band
    jv = V[G["jib"][0]:G["jib"][1]]
    z0, z1 = float(jv[:, 2].min()), float(jv[:, 2].max())
    JIB_Z = [z0 + f * (z1 - z0) for f in JIB_F]
    JIB_Z[-1] = z1 + 1.0
    mv2 = V[G["mast"][0]:G["mast"][1]]
    z0, z1 = float(mv2[:, 2].min()), float(mv2[:, 2].max())
    MAST_Z = [z0 + f * (z1 - z0) for f in np.linspace(0, 1, N_MAST_SEG + 1)]
    # the forestay, in the CANONICAL (centred) frame the labels live in
    a, b = FM.AX["jib"]
    LUFF_A = np.asarray(a, float)
    LUFF_D = np.asarray(b, float) - LUFF_A
    LUFF_D = LUFF_D / max(np.linalg.norm(LUFF_D), 1e-9)
# Hull bands CAN be split port/starboard down the centreline. Tried and
# turned off (user, 2026-10-18): the network reached 78.2% on side against a
# 50% chance -- it is learnable -- but exact region accuracy fell 0.81 -> 0.56
# and the extra tokens bought nothing for the fit, which only ever uses the
# region CENTROIDS and so cares about along-hull position, not side.
SPLIT_SIDES = False

# How finely the boat is cut up. The canonical regression is unchanged by
# this -- every pixel still carries a continuous (x, y, z) on the hull -- but
# each region contributes ONE pseudo-keypoint to the fit's correspondence
# term, so more regions means more constraints on the pose. Worth raising
# only when the labels are clean enough to support it, because a region that
# is never seen cleanly just adds a class the network guesses at.
N_HULL_BAND = 5
N_MAIN_PANEL = 3
N_JIB_PANEL = 2
N_MAST_SEG = 3


def set_granularity(hull=5, main=3, jib=2, mast=3):
    """Re-cut the boat into more (or fewer) regions."""
    global N_HULL_BAND, N_MAIN_PANEL, N_JIB_PANEL, N_MAST_SEG
    global HULL_F, MAIN_F, JIB_F, N_REGION
    N_HULL_BAND, N_MAIN_PANEL, N_JIB_PANEL, N_MAST_SEG = hull, main, jib, mast
    HULL_F = list(np.linspace(0.0, 1.0, hull + 1))
    MAIN_F = list(np.linspace(0.0, 1.0, main + 1))
    JIB_F = list(np.linspace(0.0, 1.0, jib + 1))
    N_REGION = (hull * (2 if SPLIT_SIDES else 1) + mast + main + jib)
    _recompute()


# Two more tokens beyond the parts: the FORESTAY (the jib's luff edge, a
# straight wire whose position fixes the whole foretriangle) and the RUDDER
# (the only thing aft of the transom, so it pins the stern). Both are small
# but geometrically informative in a way a big vague region is not.
N_EXTRA = 2          # forestay, rudder
N_REGION = (N_HULL_BAND * (2 if SPLIT_SIDES else 1) + N_MAST_SEG
            + N_MAIN_PANEL + N_JIB_PANEL + N_EXTRA)
FORESTAY_M = 0.12    # a jib pixel this close to the luff is called forestay


def region_of(canon, part):
    """Per-pixel region id (0..15), -1 where empty.

    Hull: 5 bands bow->stern x 2 sides. Port is y < 0 in the boat frame, so
    the split is the projected centreline, and a pixel's side is decided by
    where it sits ON THE BOAT, not where it sits in the image.
    """
    reg = np.full(part.shape, -1, np.int8)
    x, y, z = canon[..., 0], canon[..., 1], canon[..., 2]
    hull = part == 0
    band = np.full(part.shape, -1, np.int8)
    for i in range(N_HULL_BAND):
        band[hull & (x >= HULL_X[i]) & (x < HULL_X[i + 1])] = i
    band[hull & (x >= HULL_X[-1])] = N_HULL_BAND - 1
    band[hull & (x < HULL_X[0])] = 0
    reg[hull & (band >= 0)] = band[hull & (band >= 0)]
    if SPLIT_SIDES:
        stbd = hull & (y >= 0)
        reg[stbd & (band >= 0)] = band[stbd & (band >= 0)] + N_HULL_BAND
    k = N_HULL_BAND * (2 if SPLIT_SIDES else 1)
    if N_MAST_SEG <= 1:
        reg[part == 1] = k                                    # mast
    else:
        # Bands must come from the MESH, fixed once per class. Deriving them
        # from whatever mast pixels happen to be in the current image makes
        # "mast bottom" mean a different height on every sample -- and on a
        # single point it collapses entirely, which is why two of the three
        # segments came back empty.
        for i in range(N_MAST_SEG):
            hi_ = MAST_Z[i + 1] + (1e3 if i == N_MAST_SEG - 1 else 0.0)
            reg[(part == 1) & (z >= MAST_Z[i]) & (z < hi_)] = k + i
    main = part == 2
    for i in range(N_MAIN_PANEL):
        reg[main & (z >= MAIN_Z[i]) & (z < MAIN_Z[i + 1])] = k + N_MAST_SEG + i
    jib = part == 3
    base = k + N_MAST_SEG + N_MAIN_PANEL
    for i in range(N_JIB_PANEL):
        reg[jib & (z >= JIB_Z[i]) & (z < JIB_Z[i + 1])] = base + i
    extra = base + N_JIB_PANEL
    if LUFF_A is not None and jib.any():
        q = canon - LUFF_A
        off = np.linalg.norm(q - LUFF_D * (q @ LUFF_D)[..., None], axis=-1)
        reg[jib & (off < FORESTAY_M)] = extra            # forestay
    reg[part == 4] = extra + 1                            # rudder
    return reg


def region_centroids(mesh_V, groups):
    """Canonical 3D centroid of each region -- the pseudo-keypoints.

    The mast is six vertices (two rings), and the rudder eight, so splitting
    either by height leaves most bands with no vertex in them and an empty
    centroid. Both are simple extruded shapes, so sample along them instead
    of relying on where the modeller happened to put vertices.
    """
    cen = np.zeros((N_REGION, 3), np.float32)
    cnt = np.zeros(N_REGION)
    keys = ("hull", "mast", "mainsail", "jib", "rudder")
    for gi, key in enumerate(keys):
        if key not in groups:
            continue
        lo, hi = groups[key]
        pts = mesh_V[lo:hi]
        if key in ("mast", "rudder") and len(pts) >= 2:
            lo_p, hi_p = pts[np.argmin(pts[:, 2])], pts[np.argmax(pts[:, 2])]
            t = np.linspace(0, 1, 60)[:, None]
            pts = lo_p[None] * (1 - t) + hi_p[None] * t
        for v in pts:
            r = region_of(v.reshape(1, 1, 3), np.array([[gi]], np.int8))[0, 0]
            if r >= 0:
                cen[r] += v
                cnt[r] += 1
    return cen / np.maximum(cnt, 1)[:, None]



def extend_to_mask(canon, part, reg, obs):
    """Fill canonical/region labels across the WHOLE instance mask.

    Labels only exist where the fitted mesh covered the boat -- about 87% of
    it -- so roughly an eighth of every boat carried no canonical or region
    supervision. The same gap made the foreground head under-predict until it
    was retargeted at the SAM mask. Uncovered pixels are filled from their
    NEAREST labelled pixel, which is right for a convex-ish body: a pixel just
    outside the rasterised hull belongs to the hull beside it.

    Only pixels INSIDE the instance mask are filled; nothing is invented
    outside the boat.
    """
    have = np.isfinite(canon).all(2) & obs
    need = obs & ~have
    if not need.any() or not have.any():
        return canon, part, reg, have
    ys, xs = np.nonzero(have)
    from scipy.spatial import cKDTree
    tree = cKDTree(np.stack([ys, xs], 1))
    ny, nx = np.nonzero(need)
    _, idx = tree.query(np.stack([ny, nx], 1), k=1)
    sy, sx = ys[idx], xs[idx]
    canon = canon.copy(); part = part.copy(); reg = reg.copy()
    canon[ny, nx] = canon[sy, sx]
    part[ny, nx] = part[sy, sx]
    reg[ny, nx] = reg[sy, sx]
    return canon, part, reg, obs


def normalise(canon):
    return (canon - CANON_MID) / CANON_SCALE


def denormalise(z):
    return z * CANON_SCALE + CANON_MID


def crop_box(obs, pad=0.12):
    """The square crop around an instance mask, as (x0, y0, x1, y1).

    Shared so anything that has to map a prediction back to frame coordinates
    gets the SAME box the label was built in -- a second copy of this
    arithmetic is a silent way to poison a whole run.
    """
    ys, xs = np.nonzero(obs)
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    half = max(ys.max() - ys.min(), xs.max() - xs.min()) * (0.5 + pad)
    return int(cx - half), int(cy - half), int(cx + half), int(cy + half)


def build(rows, out: Path, size: int = 128, pad: float = 0.12, extend: bool = True,
          cls: str = None):
    """pad sets how much context surrounds the boat: the square half-extent
    is (0.5 + pad) * the boat's largest dimension, so pad=0.12 is a tight
    ~124% crop and pad=0.25 is ~150%. More context may help orientation (the
    horizon and neighbouring boats are informative) at the cost of resolution
    on the boat itself, since the input stays 128x128."""
    """One square sample per approved fit: image, canonical target, masks."""
    if cls is not None:
        # Labels are rendered FROM the mesh, so they are only right if the
        # mesh is the class the fit was solved against. Two boats race here.
        set_class(cls)
    import cv2
    imgs, tgts, msks, igns, regs, sams, metas = [], [], [], [], [], [], []
    parts = []
    kps, kvs = [], []
    # Keypoint topology is fixed per class, so resolve it once. The wide
    # CANDIDATE set, not the hand-named 13: which points are identifiable is a
    # question to measure, not to decide in advance, and labelling 47 costs
    # nothing over labelling 13.
    kpi, kpnames, kpmirror = KP.candidates(FM.V0, FM.G, FM.AXR)
    kp3 = KP.positions(FM.V0, kpi)
    for r in rows:
        img = r["b"]["img"]
        h, w = img.shape[:2]
        canon, cm, part = rasterise_canonical(r["p"], (h, w))
        reg = region_of(canon, part)
        obs0 = r["b"]["boat"] & ~r["ig"]
        if extend:
            canon, part, reg, cm = extend_to_mask(canon, part, reg, obs0)
        # Supervise only where the mesh AND the observed instance mask agree,
        # minus the crew: a pixel the fit covers but the detector does not is
        # not evidence about this boat.
        obs = r["b"]["boat"] & ~r["ig"]
        sup = cm & obs
        if sup.sum() < 200:
            continue
        # Square crop around the boat with a margin, so the network sees
        # context (water line, neighbouring rig) rather than a tight cutout.
        x0, y0, x1, y1 = crop_box(obs, pad)
        def crop(a, fill):
            out_ = np.full((y1 - y0, x1 - x0) + a.shape[2:], fill, a.dtype)
            sy0, sx0 = max(y0, 0), max(x0, 0)
            sy1, sx1 = min(y1, h), min(x1, w)
            out_[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = a[sy0:sy1, sx0:sx1]
            return out_
        ci = crop(img, 0)
        ct = crop(np.nan_to_num(canon, nan=0.0), 0.0)
        cs = crop(sup.astype(np.uint8), 0)
        # SAM's own instance mask, kept SEPARATELY from the supervised region.
        # The foreground head should learn the boat's true extent; the
        # canonical and region heads can only be supervised where the mesh
        # actually covered it. Training foreground on the mesh-covered subset
        # made the network systematically under-predict the boat.
        csam = crop(obs.astype(np.uint8), 0)
        cg = crop((r["ig"]).astype(np.uint8), 0)
        cr = crop(reg.astype(np.int16), -1)
        cp = crop(part.astype(np.int16), -1)
        # Named keypoints, carried through the same crop and resize. Stored in
        # normalised crop coordinates so they are independent of `size`.
        kuv, _ = KP.project(r["p"], kpi)
        ki = np.round(kuv).astype(int)
        inb = ((ki[:, 0] >= 0) & (ki[:, 0] < w) & (ki[:, 1] >= 0) & (ki[:, 1] < h))
        kv = np.zeros(len(kpi), bool)
        if inb.any():
            # Search a 3x3 neighbourhood, not the single pixel. Most of these
            # points sit ON the silhouette edge (bow, clew, masthead), where
            # the rasterised surface at the exact pixel is as often empty or
            # the far side of the boat as it is the keypoint -- testing one
            # pixel scored the bow occluded in 58% of fits it is plainly
            # visible in.
            idx = np.where(inb)[0]
            best = np.full(len(idx), np.inf)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy = np.clip(ki[idx, 1] + dy, 0, h - 1)
                    xx = np.clip(ki[idx, 0] + dx, 0, w - 1)
                    d = np.linalg.norm(canon[yy, xx] - kp3[idx], axis=1)
                    best = np.fmin(best, np.nan_to_num(d, nan=np.inf))
            kv[idx] = best < KP_TOL
        kn = np.stack([(kuv[:, 0] - x0) / max(x1 - x0, 1) * 2 - 1,
                       (kuv[:, 1] - y0) / max(y1 - y0, 1) * 2 - 1], 1)
        kv &= (np.abs(kn) < 1.0).all(1)
        ci = cv2.resize(ci, (size, size), interpolation=cv2.INTER_AREA)
        ct = cv2.resize(ct, (size, size), interpolation=cv2.INTER_NEAREST)
        cs = cv2.resize(cs, (size, size), interpolation=cv2.INTER_NEAREST)
        csam = cv2.resize(csam, (size, size), interpolation=cv2.INTER_NEAREST)
        cg = cv2.resize(cg, (size, size), interpolation=cv2.INTER_NEAREST)
        cr = cv2.resize(cr, (size, size), interpolation=cv2.INTER_NEAREST)
        cp = cv2.resize(cp, (size, size), interpolation=cv2.INTER_NEAREST)
        imgs.append(cv2.cvtColor(ci, cv2.COLOR_BGR2RGB))
        tgts.append(normalise(ct.astype(np.float32)))
        msks.append(cs.astype(bool))
        sams.append(csam.astype(bool))
        igns.append(cg.astype(bool))
        regs.append(cr.astype(np.int8))
        parts.append(cp.astype(np.int8))
        kps.append(kn.astype(np.float32))
        kvs.append(kv)
        # win/t carry through so the split can be by WINDOW or by TIME.
        # Frames inside a window are ~0.5 s apart and are near-duplicates, so
        # a frame-level split is not a held-out test -- that is what made the
        # first CSM result (0.277 m) meaningless.
        metas.append(dict(frame=int(r["b"]["frame"]), obj=int(r["b"]["obj"]),
                          win=int(r["b"].get("win", -1)),
                          t=float(r["b"].get("t", -1.0)),
                          yaw=float(r["p"][0]), scale=float(r["p"][4]),
                          px=int(obs.sum()),
                          box=(int(x0), int(y0), int(x1), int(y1))))
    np.savez_compressed(out, img=np.stack(imgs), tgt=np.stack(tgts),
                        msk=np.stack(msks), ign=np.stack(igns),
                        reg=np.stack(regs), sam=np.stack(sams),
                        part=np.stack(parts),
                        kp=np.stack(kps), kpv=np.stack(kvs),
                        kpname=np.array(kpnames),
                        kpmirror=np.asarray(kpmirror),
                        meta=np.array([str(m) for m in metas]))
    return imgs, tgts, msks, metas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--pad", type=float, default=0.12)
    ap.add_argument("--no-extend", action="store_true",
                    help="do NOT fill labels across the full instance mask")
    a = ap.parse_args()
    rows = pickle.load(open(a.rows, "rb"))
    imgs, tgts, msks, metas = build(rows, Path(a.out), size=a.size, pad=a.pad,
                                   extend=not a.no_extend)
    px = np.array([m.sum() for m in msks])
    print(f"{len(imgs)} samples at {a.size}x{a.size}")
    print(f"  supervised pixels: total {px.sum():,}, median {np.median(px):.0f} per boat")
    print(f"  frames {sorted({m['frame'] for m in metas})}")
    print(f"  wrote {a.out}")


if __name__ == "__main__":
    main()
