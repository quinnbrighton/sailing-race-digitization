"""Named points on the boat, as positions in the mesh's own topology.

The canonical-surface network predicts a continuous (x, y, z) for every pixel
and the fit then collapses each region to one centroid to use as a
pseudo-keypoint. That is a detour: a region centroid is a blurry average whose
position moves whenever part of the region is occluded or mis-segmented, so the
correspondence it yields is only ever as good as the segmentation behind it.

Named keypoints are better posed. Each one is a specific point on a one-design
boat whose 3D position is known exactly, so a predicted 2D location gives a
correspondence that can go straight into a camera solve.

They are stored as (vertex_a, vertex_b, t) blends rather than 3D coordinates so
they follow the sails through articulation -- the clew of an eased jib is
wherever that vertex ends up, which is the whole point -- and so that a point
like mid-mast, which falls between two vertices of a coarse mast, is still
defined exactly.
"""
from __future__ import annotations

import numpy as np

NAMES = ["bow", "stern", "hull_mid",
         "mast_base", "mast_mid", "mast_top",
         "jib_tack", "jib_luff_mid", "jib_clew", "jib_head",
         "main_tack", "main_leech_mid", "main_clew"]

# how far along the hull a keypoint has to move before two of them are
# the same point for our purposes
_MIN_SEP = 0.05


def _axis(V, G, AXR, key):
    lo, hi = G[key]
    P = V[lo:hi]
    a0 = np.asarray(AXR[key][0], float)
    d = np.asarray(AXR[key][1], float) - a0
    d = d / max(np.linalg.norm(d), 1e-9)
    q = P - a0
    along = q @ d
    off = q - np.outer(along, d)
    perp = np.linalg.norm(off, axis=1)
    return lo, along, perp, off


def indices(V, G, AXR):
    """(vertex_a, vertex_b, t) per name, for the currently built mesh."""
    out = {}

    def one(name, i):
        out[name] = (int(i), int(i), 0.0)

    def blend(name, a, b, t):
        out[name] = (int(out[a][0]), int(out[b][0]), float(t))

    hl, hh = G["hull"]
    hv = V[hl:hh]
    one("bow", hl + np.argmin(hv[:, 0]))
    # On the centreline, not the transom corner: a mirrored image is a valid
    # view of the same boat only if every keypoint maps to ITSELF under
    # reflection, and the corner maps to the other corner, which is not in
    # this set. Mirroring is the one augmentation that adds real pose coverage
    # here, so the keypoint set has to be reflection-closed.
    aft = hv[:, 0] > hv[:, 0].max() - 0.05
    one("stern", hl + np.where(aft)[0][np.argmin(np.abs(hv[aft, 1]))])
    mid = (hv[:, 0].min() + hv[:, 0].max()) / 2
    band = np.where(np.abs(hv[:, 0] - mid) < 0.15)[0]
    one("hull_mid", hl + (band[np.argmax(hv[band, 2])] if len(band) else 0))

    ml, mh = G["mast"]
    mv = V[ml:mh]
    one("mast_base", ml + np.argmin(mv[:, 2]))
    one("mast_top", ml + np.argmax(mv[:, 2]))
    blend("mast_mid", "mast_base", "mast_top", 0.5)

    lo, along, perp, off = _axis(V, G, AXR, "jib")
    one("jib_tack", lo + np.argmin(along))
    one("jib_head", lo + np.argmax(along))
    one("jib_clew", lo + np.argmax(perp))
    # on the luff, half way up: nearest the axis within the middle band
    span = along.max() - along.min()
    mb = np.abs(along - (along.min() + 0.5 * span)) < 0.15 * span
    one("jib_luff_mid", lo + (np.where(mb)[0][np.argmin(perp[mb])] if mb.any() else 0))

    lo, along, perp, off = _axis(V, G, AXR, "mainsail")
    one("main_tack", lo + np.argmin(along + perp))
    one("main_clew", lo + np.argmax(perp))
    # On the leech, half way up. Taking the largest perp distance alone picks a
    # stray vertex forward of the mast on the c420 planform, so measure distance
    # along the clew's own direction instead -- that is what "out the leech"
    # means, and it has a sign.
    span = along.max() - along.min()
    cd = off[out["main_clew"][0] - lo]
    cd = cd / max(np.linalg.norm(cd), 1e-9)
    mb = np.abs(along - (along.min() + 0.5 * span)) < 0.12 * span
    sc = np.where(mb, off @ cd, -1e9)
    one("main_leech_mid", lo + np.argmax(sc))

    # No rudder keypoint. The blade lives below the hull datum, so the mesh
    # occludes it in every one of the 147 approved fits (0% visible) and the
    # water occludes it in reality; the head above the waterline is 0.3% of the
    # boat's pixels, which is not a point a network can be asked to find.
    return [out[n] for n in NAMES]


def positions(V, kp):
    """3D position of each keypoint given a vertex array of the same mesh."""
    a = np.array([k[0] for k in kp])
    b = np.array([k[1] for k in kp])
    t = np.array([k[2] for k in kp])[:, None]
    return V[a] * (1.0 - t) + V[b] * t


def project(p, kp):
    """2D image position of each keypoint under pose p, and its camera depth."""
    import fit_mesh_to_mask as FM
    u, v, depth, _ = FM.project_full(np.asarray(p, float))
    uv = np.stack([u, v], 1)
    return positions(uv, kp), positions(depth[:, None], kp)[:, 0]


# ---------------------------------------------------------------------------
# A wide candidate set, for finding out which points are actually identifiable
# rather than deciding in advance. The 13 named points above are the ones a
# sailor would name; that is not the same as the ones a network can find or an
# image feature can pin down. So place ~50 spread over the whole boat, label
# them all for free from the same approved fits, and let the held-out error and
# a descriptor-matching test say which ones hold.
# ---------------------------------------------------------------------------

N_STATION = 9          # hull sheer stations, port and starboard
N_MAST = 5             # heights up the mast
SAIL_FRACS = (0.25, 0.5, 0.75)


def _sheer(V, hl, hv, x, side):
    """The gunwale at station x on one side: the OUTBOARD-most vertex.

    Not the highest -- the hull carries a deck crown on the centreline that is
    a centimetre above the gunwale, so a max-z pick returned the same
    centreline point for every port station and the real gunwale for every
    starboard one, which is both wrong and asymmetric.
    """
    sel = np.abs(hv[:, 0] - x) < 0.12
    if not sel.any():
        return None
    idx = np.where(sel)[0]
    return hl + int(idx[np.argmax(side * hv[idx, 1])])


def _edge(lo, along, perp, off, frac, which, cd):
    """A point on a sail's luff or leech at a fraction of its height."""
    span = along.max() - along.min()
    tgt = along.min() + frac * span
    band = np.abs(along - tgt) < 0.10 * span
    if not band.any():
        band = np.abs(along - tgt) < 0.20 * span
    idx = np.where(band)[0]
    d = off[idx] @ cd
    return lo + int(idx[np.argmax(d) if which == "leech" else np.argmin(d)])


def candidates(V, G, AXR):
    """(keys, names, mirror) for a ~50-point candidate set.

    `mirror` is the index permutation under reflection across the centreline.
    The named set above was kept reflection-closed by hand; a set with port and
    starboard deck stations in it cannot be, so the permutation is carried
    explicitly and mirror augmentation applies it. Without that, a flipped
    image teaches the net that the port deck edge is the starboard one.
    """
    keys, names = [], []
    mirror_of = {}

    def add(name, i, twin=None):
        names.append(name)
        keys.append((int(i), int(i), 0.0))
        if twin:
            mirror_of[name] = twin

    def addb(name, a, b, t):
        ia = keys[names.index(a)][0]
        ib = keys[names.index(b)][0]
        names.append(name)
        keys.append((int(ia), int(ib), float(t)))

    hl, hh = G["hull"]
    hv = V[hl:hh]
    x0, x1 = hv[:, 0].min(), hv[:, 0].max()
    add("bow", hl + int(np.argmin(hv[:, 0])))
    aft = hv[:, 0] > x1 - 0.05
    # The aft DECK centre, not the keel: min |y| alone picks the centreline
    # point at the bottom of the transom, 0.3 m under water.
    ai = np.where(aft)[0]
    ac = ai[np.abs(hv[ai, 1]) < 0.1]
    add("stern", hl + int((ac if len(ac) else ai)[np.argmax(hv[ac if len(ac) else ai, 2])]))
    for s in range(N_STATION):
        x = x0 + (s + 0.5) / N_STATION * (x1 - x0)
        for side, tag in ((-1.0, "p"), (1.0, "s")):
            i = _sheer(V, hl, hv, x, side)
            if i is not None:
                add(f"sheer{s}{tag}", i, twin=f"sheer{s}{'s' if tag == 'p' else 'p'}")
    # transom corners, the one hull feature with a hard edge in the image
    for side, tag in ((-1.0, "p"), (1.0, "s")):
        sel = np.where(aft & (np.sign(hv[:, 1]) == side))[0]
        if len(sel):
            add(f"transom_{tag}", hl + int(sel[np.argmax(np.abs(hv[sel, 1]))]),
                twin=f"transom_{'s' if tag == 'p' else 'p'}")

    ml, mh = G["mast"]
    mv = V[ml:mh]
    add("mast_base", ml + int(np.argmin(mv[:, 2])))
    add("mast_top", ml + int(np.argmax(mv[:, 2])))
    for j in range(1, N_MAST - 1):
        addb(f"mast{j}", "mast_base", "mast_top", j / (N_MAST - 1))
    # The GOOSENECK: the mast at boom height. It needs to be its own point
    # because the mainsail's own tack VERTEX is not there -- `main_tack` sits
    # 0.54 m aft and 0.24 m to the side of it in this mesh, so scoring a
    # gooseneck click against `main_tack` charges 0.59 m of definition mismatch
    # to the pose.
    #
    # The height comes from the MESH, not a constant: the mainsail's luff
    # starts at the gooseneck by construction, so the lowest luff vertex gives
    # it. A hard-coded fraction was wrong twice over -- it had been derived
    # from `main_tack`, the very point that is misplaced.
    mlo, mhi = G["mainsail"]
    a0 = np.asarray(AXR["mainsail"][0], float)
    dm = np.asarray(AXR["mainsail"][1], float) - a0
    dm = dm / max(np.linalg.norm(dm), 1e-9)
    qm = V[mlo:mhi] - a0
    alm = qm @ dm
    pem = np.linalg.norm(qm - np.outer(alm, dm), axis=1)
    luff = pem < (pem.min() + 0.12 * (pem.max() - pem.min()))
    z_goose = float(V[mlo:mhi][luff][np.argmin(alm[luff]), 2])
    zb = float(V[keys[names.index("mast_base")][0], 2])
    zt = float(V[keys[names.index("mast_top")][0], 2])
    f = float(np.clip((z_goose - zb) / max(zt - zb, 1e-9), 0.0, 1.0))
    addb("gooseneck", "mast_base", "mast_top", f)

    for part, pre in (("mainsail", "main"), ("jib", "jib")):
        lo, along, perp, off = _axis(V, G, AXR, part)
        clew = lo + int(np.argmax(perp))
        cd = off[clew - lo]
        cd = cd / max(np.linalg.norm(cd), 1e-9)
        add(f"{pre}_tack", lo + int(np.argmin(along + perp)))
        add(f"{pre}_clew", clew)
        if pre == "jib":
            add(f"{pre}_head", lo + int(np.argmax(along)))
        for f in SAIL_FRACS:
            # The mainsail's luff is the mast and its head is the masthead, so
            # those candidates would be duplicates of mast points to within
            # 3 cm. Only the jib has a luff of its own, standing off the
            # forestay.
            if pre == "jib":
                add(f"{pre}_luff{int(f*100)}",
                    _edge(lo, along, perp, off, f, "luff", cd))
            add(f"{pre}_leech{int(f*100)}",
                _edge(lo, along, perp, off, f, "leech", cd))
        # two points across the foot, where the sail meets the boom / deck
        span = along.max() - along.min()
        base = np.where(along < along.min() + 0.12 * span)[0]
        d = off[base] @ cd
        for f in (0.33, 0.66):
            tgt = d.min() + f * (d.max() - d.min())
            add(f"{pre}_foot{int(f*100)}",
                lo + int(base[np.argmin(np.abs(d - tgt))]))
        # mid-sail interior: smooth cloth, so a hard case on purpose
        midb = np.abs(along - (along.min() + 0.5 * span)) < 0.10 * span
        if midb.any():
            idx = np.where(midb)[0]
            dd = off[idx] @ cd
            tgt = dd.min() + 0.5 * (dd.max() - dd.min())
            add(f"{pre}_mid", lo + int(idx[np.argmin(np.abs(dd - tgt))]))

    if "rudder" in G:
        lo, hi = G["rudder"]
        rv = V[lo:hi]
        sel = np.where(rv[:, 0] > rv[:, 0].max() - 0.05)[0]
        add("rudder_head", lo + int(sel[np.argmax(rv[sel, 2])]))

    # Drop candidates that landed on top of an earlier one. Two points 1 cm
    # apart on a boat 34 px wide are the same pixel, and asking the net to tell
    # them apart only teaches it that both answers are wrong.
    P = positions(V, keys)
    keep, kept_pos = [], []
    for i in range(len(names)):
        if kept_pos and min(np.linalg.norm(np.array(kept_pos) - P[i], axis=1)) < 0.06:
            continue
        keep.append(i)
        kept_pos.append(P[i])
    # A port/starboard pair has to survive or fall together, or the mirror
    # permutation would quietly map a one-sided point to itself.
    kn = {names[i] for i in keep}
    keep = [i for i in keep
            if names[i] not in mirror_of or mirror_of[names[i]] in kn]
    names = [names[i] for i in keep]
    keys = [keys[i] for i in keep]
    mirror = np.arange(len(names))
    pos = {n: i for i, n in enumerate(names)}
    for n, tw in mirror_of.items():
        if n in pos and tw in pos:
            mirror[pos[n]] = pos[tw]
    return keys, names, mirror
