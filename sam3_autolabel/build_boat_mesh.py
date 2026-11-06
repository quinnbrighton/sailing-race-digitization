"""Canonical 420 mesh, built from the project's own calibrated template.

For Canonical Surface Mapping (Kulkarni et al., ICCV 2019) every pixel is
mapped onto a fixed 3D model, so keypoints stop being something you detect:
you mark tip/bow/stern ONCE here, and they transfer to every image and every
viewpoint, including when occluded.

That works unusually well for this footage because college 420s are
ONE-DESIGN -- the canonical model is not an abstraction over a category, it is
the actual boat, with known dimensions.

Geometry comes from boat_template_fit.json (calibrated by eye against the
footage, 2026-09-19) and the solver's keypoint template, so the mesh is in the
SAME frame the solver already uses:
    x  along the hull, bow NEGATIVE, stern positive
    y  athwartships, starboard positive
    z  up, still water at z = 0
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import sail_geometry as SG

ROOT = Path(__file__).resolve().parent.parent


TEMPLATES = {"c420": "boat_template_fit.json", "cfj": "boat_template_cfj.json"}


def template_for(cls):
    return ROOT / TEMPLATES[cls]


def load_dims(path=None):
    p = Path(path or ROOT / "boat_template_fit.json")
    d = json.loads(p.read_text())
    kp = {k: np.array(d[k], float) for k in ("bow", "stern", "base", "tip")}
    return kp, d["dims"]


def _halfbeam(t, beam, bow_frac):
    """Half-beam along the hull. t = 0 at bow, 1 at transom.

    A 420 carries its beam well aft and ends in a transom, so this rises
    quickly from a point at the stem, peaks around 65% aft, and stays wide at
    the transom rather than tapering to a point.
    """
    b = beam / 2.0
    rise = np.clip(t / max(bow_frac, 1e-6), 0, 1) ** 0.75      # fine entry
    aft = 1.0 - 0.18 * np.clip((t - 0.65) / 0.35, 0, 1) ** 2   # slight tuck
    return b * rise * aft


# The whole rig sits this far aft of where the hull geometry alone would put
# it: mast step, masthead and jib tack all move together, so the rig keeps
# its shape and only its position on the hull changes (user, 2026-10-17).
RIG_AFT = 0.0762        # 3 inches


def _point_on_mast_at_range(base, tip, frm, dist):
    """Point up the mast at straight-line distance `dist` from `frm`.

    The jib head used to sit at an arbitrary 0.74 of mast height, which left
    the forestay length disagreeing with the class jib luff. Solving it
    instead makes the forestay the measured 3500 mm.
    """
    d = tip - base
    L = max(np.linalg.norm(d), 1e-9)
    u = d / L
    q = frm - base
    b = float(q @ u)
    c = float(q @ q) - dist ** 2
    disc = b * b - c
    if disc < 0:                       # unreachable: clamp to the nearest point
        t = np.clip(b, 0.0, L)
    else:
        t = b + np.sqrt(disc)
        if not (0.0 <= t <= L):
            t = np.clip(b - np.sqrt(disc), 0.0, L)
    return base + u * t


def build(n_stations=40, n_girth=11, dims_path=None, n_sail_span=14,
          cls=None,
          n_sail_chord=9, draft_main=0.11, draft_jib=0.09, roach=0.0):
    if cls is not None:
        # Two classes race in this fleet: a Club/Z420 and a Club Flying
        # Junior. They differ in hull length, beam and every sail dimension,
        # so the class has to be chosen before anything is built.
        SG.set_class(cls)
        if dims_path is None:
            dims_path = template_for(cls)
    kp, D = load_dims(dims_path)
    x_bow, x_stern = float(kp["bow"][0]), float(kp["stern"][0])
    z_bow, z_stern = float(kp["bow"][2]), float(kp["stern"][2])
    beam = float(D["beam"])
    # Freeboard and draft, referenced to the WATERLINE -- not a depth hung off
    # the keypoints. Lofting down from bow/stern (z +0.156 / -0.214) with a
    # hardcoded 0.42 depth put 90% of the hull under water, gave the transom
    # NEGATIVE freeboard, and left an above-water band 0.086 m tall over a
    # 4.19 m length (49:1). The body existed but barely projected, so the fit
    # saw a flat plate. A 420 floats with roughly a third of a metre of
    # topside showing and a canoe body only ~0.17 m deep.
    water = float(D.get("float_z", 0.09))
    fb_mid = float(D.get("freeboard_mid", 0.33))    # sheer above water amidships
    fb_bow = float(D.get("freeboard_bow", 0.46))    # sheer springs up forward
    fb_stern = float(D.get("freeboard_stern", 0.30))
    draft = float(D.get("canoe_draft", 0.17))       # keel below water amidships

    V, F, groups = [], [], {}

    def add(vs, fs, name):
        off = len(V)
        groups[name] = (off, off + len(vs))
        V.extend(vs)
        F.extend([(a + off, b + off, c + off) for a, b, c in fs])

    # ---- hull: loft a V cross-section along the centreline ----------------
    ts = np.linspace(0, 1, n_stations)
    xs = x_bow + ts * (x_stern - x_bow)
    # Sheer line: springs up at the bow, lowest around two-thirds aft, lifting
    # slightly to the transom -- measured from the waterline, so freeboard is
    # positive everywhere and the topsides actually show.
    # Clip inside each branch: np.where evaluates BOTH, and the aft term
    # raises a negative base to a fractional power for forward stations,
    # producing NaN that np.where then silently discards.
    fwd = np.clip(ts / 0.5, 0, 1)
    aft = np.clip((ts - 0.5) / 0.5, 0, 1)
    sheer = water + np.where(ts < 0.5,
                             fb_bow + (fb_mid - fb_bow) * fwd ** 0.8,
                             fb_mid + (fb_stern - fb_mid) * aft ** 1.3)
    # Rocker: the canoe body is deepest around 55% aft and rises to the ends.
    rocker = np.clip(np.sin(np.pi * np.clip(ts * 1.05, 0, 1)) ** 0.7, 0, 1)
    rings = []
    for t, x, zs, rk in zip(ts, xs, sheer, rocker):
        hb = _halfbeam(t, beam, float(D["bow_frac"]))
        zk = water - draft * rk                     # keel, below the waterline
        ring = []
        for g in np.linspace(-1, 1, n_girth):          # port -> keel -> stbd
            y = hb * g
            z = zk + (zs - zk) * (abs(g) ** 1.7)        # rounded bilge
            ring.append((x, y, z))
        rings.append(ring)
    hv, hf = [], []
    for r in rings:
        hv.extend(r)
    for i in range(n_stations - 1):
        for j in range(n_girth - 1):
            a = i * n_girth + j
            b = a + 1
            c = a + n_girth
            d = c + 1
            hf += [(a, c, b), (b, c, d)]
    # deck: close the sheer with a centreline strip
    deck0 = len(hv)
    for i, (t, x, zs) in enumerate(zip(ts, xs, sheer)):
        hv.append((x, 0.0, zs + 0.02))
    for i in range(n_stations - 1):
        pl, pr = i * n_girth, i * n_girth + (n_girth - 1)
        nl, nr = (i + 1) * n_girth, (i + 1) * n_girth + (n_girth - 1)
        cm, cn = deck0 + i, deck0 + i + 1
        hf += [(pl, cm, nl), (nl, cm, cn), (pr, nr, cm), (nr, cn, cm)]
    # transom
    last = (n_stations - 1) * n_girth
    for j in range(n_girth - 2):
        hf.append((last, last + j + 1, last + j + 2))
    add(hv, hf, "hull")

    # ---- mast: thin triangular prism from base to tip ---------------------
    base, tip = kp["base"], kp["tip"]
    r = 0.045
    mv, mf = [], []
    for p in (base, tip):
        for a in (0, 2.094, 4.189):
            mv.append((p[0] + r * np.cos(a), p[1] + r * np.sin(a), p[2]))
    for j in range(3):
        k = (j + 1) % 3
        mf += [(j, k, j + 3), (k, k + 3, j + 3)]
    add(mv, mf, "mast")

    # ---- sails: cambered surfaces from the class measurement rules --------
    # These were single flat triangles with invented vertices (the clew sat at
    # base + 2.30), which made the main 6.05 m^2 against a class 7.4 and gave
    # the silhouette fit no way to represent roach or belly. See
    # sail_geometry.py for the rule dimensions and the area/leech checks.
    boom_z = float(D["boom_z"])
    mast_u = (tip - base) / max(np.linalg.norm(tip - base), 1e-9)

    def place(Vs, origin, up, side=1.0):
        """Map sail-plane (u aft, v up luff, w belly) into the boat frame."""
        up = np.asarray(up, float)
        up = up / max(np.linalg.norm(up), 1e-9)
        ax = np.array([1.0, 0.0, 0.0])              # aft along the hull
        aft = ax - up * float(ax @ up)              # aft, perpendicular to luff
        n = np.linalg.norm(aft)
        aft = aft / n if n > 1e-9 else np.array([1.0, 0.0, 0.0])
        out = np.array([0.0, side, 0.0])            # belly athwartships
        return (np.asarray(origin, float)
                + np.outer(Vs[:, 0], aft)
                + np.outer(Vs[:, 1], up)
                + np.outer(Vs[:, 2], out))

    # The whole mainsail sits lower than the rig geometry implies: a straight
    # vertical drop, applied to the sail alone so the jib and hull are
    # untouched. A consequence worth knowing: the sail's tack then hangs below
    # the gooseneck rather than on it -- this is a correction to where the
    # sail IS, not a claim about how it attaches.
    main_drop = float(D.get("main_drop", 0.3048))
    hoist = SG.solve_main_hoist()
    # roach: 1.0 = the class cross-widths, 0.0 = a pure triangle on the same
    # foot and hoist. Default is now 0 -- the planform is TRIANGULAR by
    # request (user, 2026-10-17); the class cross-widths rendered fuller
    # than these sails look in the footage.
    prof = SG.main_profile_blend(float(np.clip(roach, 0.0, 1.0)))
    mv, mf, _ = SG.build_sail(prof, hoist,
                              n_span=n_sail_span, n_chord=n_sail_chord,
                              draft=draft_main, curved=True)
    main_tack = base + mast_u * boom_z
    mvp = place(mv, main_tack, mast_u)
    mvp[:, 2] -= main_drop
    add([tuple(q) for q in mvp], [tuple(f) for f in mf], "mainsail")

    # Jib: luff IS the forestay, so the head is placed to make the forestay
    # exactly the class jib luff (3500 mm) rather than a guessed mast fraction.
    # Jib tack: at the STEM HEAD, an inch aft of the hull's forward tip and
    # sitting on it. It used to be 0.25 m aft and 0.10 m above the bow
    # keypoint -- and that keypoint's z predates giving the hull real
    # freeboard, so it sat in mid-air forward of the boat. Take the point
    # from the hull mesh instead of a number, so it tracks the hull.
    hl, hh = groups["hull"]
    HV = np.array(V[hl:hh], float)
    fwd = HV[np.isclose(HV[:, 0], HV[:, 0].min(), atol=1e-6)]
    stem = fwd[np.argmax(fwd[:, 2])]              # highest point of the stem
    tack = np.array([stem[0] + 0.0254 + RIG_AFT, 0.0, stem[2]])
    jluff = SG.JIB["luff"] / 1000.0
    # The jib head does NOT reach the forestay's mast attachment: there is
    # roughly a foot of bare wire above the head. So the STAY runs the jib
    # luff plus that gap, while the sail occupies only the lower part.
    stay_len = jluff + SG.JIB_HEAD_GAP
    head = _point_on_mast_at_range(base, tip, tack, stay_len)
    jv, jf, _ = SG.build_sail(SG.jib_width_profile, jluff,
                              n_span=n_sail_span, n_chord=n_sail_chord,
                              draft=draft_jib)
    # built with hoist = jluff along the stay, so the top of the sail stops
    # SG.JIB_HEAD_GAP short of `head`, leaving the bare wire visible.
    add([tuple(q) for q in place(jv, tack, head - tack)],
        [tuple(f) for f in jf], "jib")


    # ---- rudder ----------------------------------------------------------
    # The piece ABOVE the waterline is measured, not assumed: it is the part
    # of SAM's mask that sits aft of a hand-traced transom, un-projected onto
    # the centreline plane -- 0.242 m aft by 0.403 m tall. It is white, it is
    # in every instance mask, and leaving it out made the solver stretch the
    # hull aft to explain it, so it is scored AS HULL.
    # The submerged blade is bounded by International 420 rule C.8.3(a): no
    # part more than 540 mm below the hull datum point, and the leading edge
    # not forward of the vertical through it. Club 420 C.6.2 races the rudder
    # fully down at all times, so there is only one configuration to model.
    rud = D.get("rudder", {})
    r_c = float(rud.get("head_chord", 0.242))
    r_lo = float(rud.get("head_z_lo", 0.047))
    r_hi = float(rud.get("head_z_hi", 0.450))
    r_deep = float(rud.get("below_hdp", 0.540))
    r_tip = float(rud.get("tip_chord", 0.150))
    r_half = float(rud.get("thickness", 0.018)) / 2.0
    x_t = float(kp["stern"][0])                  # leading edge on the transom
    hdp = float(np.min([v[2] for v in V[groups["hull"][0]:groups["hull"][1]]]))

    def _plate(z_hi, z_lo, c_hi, c_lo, name):
        vs = []
        for zz, ch in ((z_hi, c_hi), (z_lo, c_lo)):
            for yy in (-r_half, r_half):
                vs.append((x_t, yy, zz)); vs.append((x_t + ch, yy, zz))
        fs = [(0, 1, 5), (0, 5, 4), (2, 3, 7), (2, 7, 6),
              (0, 4, 6), (0, 6, 2), (1, 3, 7), (1, 7, 5)]
        add(vs, fs, name)

    _plate(r_hi, r_lo, r_c, r_c, "rudder")                    # above water
    _plate(r_lo, hdp - r_deep, r_c, r_tip, "rudder_blade")    # submerged

    kps = {"bow": kp["bow"].tolist(), "stern": kp["stern"].tolist(),
           "base": kp["base"].tolist(), "tip": kp["tip"].tolist()}
    # Hinge axes. The sails are NOT rigid in the boat frame: the mainsail
    # swings about the mast and the jib about the forestay, so silhouette
    # changes with trim and point of sail. Treating them as fixed would make
    # any silhouette fit measure trim error rather than hull shape.
    axes = {"mainsail": (kp["base"].tolist(), kp["tip"].tolist()),
            "jib": (tack.tolist(), head.tolist())}
    return np.array(V, float), np.array(F, int), groups, kps, axes


def _rot_about(p, a, b, ang):
    """Rotate points p about the line a->b by ang radians (Rodrigues)."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    k = b - a
    n = np.linalg.norm(k)
    if n < 1e-9:
        return p
    k = k / n
    q = p - a
    c, s = np.cos(ang), np.sin(ang)
    out = q * c + np.cross(k, q) * s + np.outer(q @ k, k) * (1 - c)
    return out + a


def articulate(V, groups, axes, theta_main=0.0, theta_jib=0.0):
    """Swing the sails about mast and forestay. Returns a new vertex array."""
    W = V.copy()
    for name, ang in (("mainsail", theta_main), ("jib", theta_jib)):
        if abs(ang) < 1e-9 or name not in groups or name not in axes:
            continue
        lo, hi = groups[name]
        a, b = axes[name]
        W[lo:hi] = _rot_about(W[lo:hi], a, b, ang)
    return W


def write_obj(path, V, F, groups):
    lines = ["# canonical 420, metres, x=along hull (bow -x), y=stbd, z=up"]
    for v in V:
        lines.append(f"v {v[0]:.5f} {v[1]:.5f} {v[2]:.5f}")
    for name, (lo, hi) in groups.items():
        lines.append(f"g {name}")
        for f in F:
            if lo <= f[0] < hi:
                lines.append(f"f {f[0]+1} {f[1]+1} {f[2]+1}")
    Path(path).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    V, F, G, K, AX = build()
    write_obj("boat420.obj", V, F, G)
    json.dump({"keypoints": K, "hinge_axes": {k: [list(a), list(b)] for k,(a,b) in AX.items()},
               "groups": {k: list(v) for k, v in G.items()},
               "n_vertices": len(V), "n_faces": len(F),
               "frame": "x along hull (bow negative), y starboard, z up, water z=0"},
              open("boat420_meta.json", "w"), indent=2)
    print(f"vertices {len(V)}  faces {len(F)}")
    for k, (lo, hi) in G.items():
        print(f"  {k:<10} verts {hi-lo}")
    for nm in ("mainsail", "jib"):
        lo, hi = G[nm]
        fs = np.array([f for f in F if lo <= f[0] < hi])
        print(f"  {nm} cambered surface area "
              f"{SG.surface_area(V, fs):.3f} m^2")
    print("extent  x %.2f..%.2f   y %.2f..%.2f   z %.2f..%.2f"
          % (V[:,0].min(), V[:,0].max(), V[:,1].min(), V[:,1].max(),
             V[:,2].min(), V[:,2].max()))
    for k, v in K.items():
        print(f"  keypoint {k:<6} {np.round(v,3)}")
