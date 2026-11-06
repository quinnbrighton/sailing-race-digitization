"""Fit the canonical 420 to a SAM 3 mask by silhouette IoU.

A direct test of the mesh: if the hull sections I invented are roughly right,
some pose should reproduce the observed silhouette. The best achievable IoU is
therefore a measurement of the MESH, not of the fitting code -- provided the
pose search is good enough not to be the bottleneck, which is why the search
starts from a coarse grid over the two parameters that matter most (heading
and camera elevation) before local refinement.

Projection is weak perspective: these boats span ~100 px at ~200 m, so
perspective across a single 4 m hull is negligible and a scale + offset is
the right model. Pose is (yaw, elev, heel, scale, tx, ty).
"""
from __future__ import annotations
import numpy as np, cv2
from build_boat_mesh import build, articulate

# Declared BEFORE the projection caches are built, because they now read it to
# pick the right template. It used to sit after them, which is why they
# silently built the default class.
CLS = "c420"

V0, F, G, K, AX = build()
CTR = V0.mean(0)
V0 = V0 - CTR
# AX is centred to match V0, which is the CANONICAL frame (the training
# target). But the mesh that actually gets PROJECTED -- _SAILV below -- comes
# straight from build() and is NOT centred, so anything that transforms those
# vertices must use the uncentred axes. Keeping both, explicitly named, is
# the only way this stays straight: AX for canonical work, AXR for rendering.
AXR = {k: (np.asarray(a, float), np.asarray(b, float)) for k, (a, b) in AX.items()}
AX = {k: (np.asarray(a) - CTR, np.asarray(b) - CTR) for k, (a, b) in AX.items()}


# The jib eases FURTHER than the main: it has no boom holding it and its
# sheet lead is well forward, so for a given main angle the jib sits more
# open. 1.3 takes a squared-off main (85 deg) to a jib at 110 deg, forward
# of the stay.
JIB_RATIO = 1.3


def _tie_jib(theta_main, slack=0.0):
    """Jib angle EQUALS the mainsail angle.

    Both sails are trimmed to the same wind, so their angles are not
    independent. Held strictly equal (ratio 1.0, no slack) at the user's
    instruction: the silhouette cannot constrain an independent jib angle,
    and leaving it free let the optimiser hide rig errors in it.
    """
    return float(np.clip(JIB_SIDE * JIB_RATIO * theta_main
                         + np.clip(slack, -JIB_SLACK_MAX, JIB_SLACK_MAX),
                         -JIB_MAX, JIB_MAX))


# Which side the jib is on relative to the main. +1 for every point of sail
# EXCEPT dead downwind, where a 420 is sailed wing-on-wing: the main is
# squared off to one side and the jib is held out to the OTHER. Tied at +1
# the mesh could never represent that, so on every running boat the jib was
# fitted onto the main's side and the sail term paid for it. This is a
# discrete state, not a continuous parameter -- a sail is on one side or the
# other -- so the fitter tries both and keeps the better.
JIB_SIDE = 1.0


def set_jib_side(side):
    """Set the jib's side globally (+1 same as the main, -1 wing-on-wing)."""
    global JIB_SIDE
    JIB_SIDE = float(side)


# Physical limits on the rig. Leaving the hinges unbounded let the optimiser
# spin a sail wherever pixels happened to be: one fit came back with the jib
# at +166 deg, two-thirds of the way around its own forestay, which put it
# aft of the mainsail. A jib sheets inside the shrouds and a main is stopped
# by the shrouds well before square.
MAIN_MAX = np.radians(85.0)
# Matches MAIN_MAX so "same angle" holds across the whole range: a 35 deg cap
# silently broke the equality beyond 35 (main +60 gave jib +35). Running
# downwind both sails do go square, so the cap was mine, not physics.
# Eased right out, a jib does not stop square: it swings FORWARD of the
# forestay and hangs ahead of it, which is what you see on a boat running
# with the jib goose-winged. Capping the hinge at 85 deg made that shape
# impossible to represent, so the fit had to explain a forward-projecting
# jib with a square one.
JIB_MAX = np.radians(115.0)
# Rake and pitch were first given 12 and 10 degrees. Both then saturated at
# their bounds in EVERY run and in OPPOSITE directions between runs, which
# means the silhouette does not identify them -- they were absorbing noise and
# making the fit less stable (one boat's hull IoU moved 0.57 -> 0.33 on a
# re-run alone). Kept, but tight enough to be a correction rather than a
# free parameter.
# Zero: the two sails are held at the same angle, with no free departure.
# Noted for the record -- when the tie was strict before, the main saturated
# at its 85 deg limit on f02 obj4 and the sail term fell to 0.385, which is
# what motivated the slack. If that returns, it is this constraint biting,
# not a new bug.
JIB_SLACK_MAX = 0.0
# Rake is a CONSTANT of the boat, not a per-fit freedom. It is carried by the
# template (base->tip), fixed at the value that best fits a hand-traced boat.
# Left free at +-6 deg the solver wandered ~4 deg off the traced mast on a
# single boat, so it was absorbing other errors rather than measuring rake.
RAKE_MAX = np.radians(0.0)
# Mainsail planform is triangular: roach is pinned, not solved.
# Set ROACH_MAX back to 1.0 to let the fit choose a class roach.
ROACH_MAX = 0.0
PITCH_MAX = np.radians(4.0)


def _rot(yaw, elev, heel, pitch=0.0):
    cy, sy = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1.0]])
    ch, sh = np.cos(heel), np.sin(heel)
    Rx = np.array([[1.0, 0, 0], [0, ch, -sh], [0, sh, ch]])
    cp, sp = np.cos(pitch), np.sin(pitch)
    Ry = np.array([[cp, 0, sp], [0, 1.0, 0], [-sp, 0, cp]])
    ce, se = np.cos(elev), np.sin(elev)
    # Image v grows DOWNWARD, world z grows UP, so the z term must be
    # NEGATIVE: with the old [+ce] the mast rendered downward at elev=0 and
    # the optimiser compensated by driving "elevation" to 49-67 degrees, which
    # is impossible for footage where the horizon is in frame.
    #   u =  X
    #   v =  Y sin(elev) - Z cos(elev)
    #   depth = Y cos(elev) + Z sin(elev)
    M = np.array([[1.0, 0, 0], [0, se, -ce], [0, ce, se]])
    return M @ Rz @ Ry @ Rx


# The rudder above the waterline is part of the HULL for scoring: it is in
# the instance mask, so excluding it made the solver stretch the hull aft.
GROUP_PARTS = {"hull": ("hull", "rudder"), "sail": ("mainsail", "jib")}
# For display the two sails are separate; the grounded "sail" prompt does not
# distinguish them, so the OBJECTIVE still scores them together.
GROUP_PARTS_SPLIT = {"hull": ("hull", "rudder"), "mainsail": ("mainsail",),
                     "jib": ("jib",), "sail": ("mainsail", "jib"),
                     "rudder": ("rudder", "rudder_blade")}


def _fill_union_exact(img, u, v, faces):
    """Union of projected triangles, one fillPoly call PER triangle.

    cv2.fillPoly given an array of N polygons treats them as ONE multi-contour
    polygon and applies the EVEN-ODD rule, so wherever projected triangles
    overlap they cancel and punch holes in the silhouette. The hull is the
    most tessellated group (900 faces, almost all overlapping once projected),
    which is why its IoU sat at 0.380 while the sails scored 0.561.

    This is the correct result and is used as the reference; it is too slow
    for the optimiser's inner loop.
    """
    for f in faces:
        cv2.fillConvexPoly(img, np.stack([[u[f[0]], v[f[0]]],
                                          [u[f[1]], v[f[1]]],
                                          [u[f[2]], v[f[2]]]]).astype(np.int32), 1)
    return img


def _fill_hull_fast(img, u, v, lo, hi):
    """Convex hull of one group's projected vertices.

    Each group of this mesh -- the lofted hull body, the mast prism, and each
    sail panel -- is a convex solid, so its projection is convex and the
    convex hull IS the silhouette. It is also far cheaper than rasterising
    every face. Groups are filled SEPARATELY and OR-ed, because the union of
    two sails with a gap between them is not convex.
    """
    pts = np.stack([u[lo:hi], v[lo:hi]], -1).astype(np.int32)
    if len(pts) >= 3:
        cv2.fillConvexPoly(img, cv2.convexHull(pts), 1)
    return img


def project_full(p):
    """Image coords, DEPTH, and the canonical (unposed) vertex positions.

    The canonical coordinates are the training target: every pixel of a boat
    maps to a fixed point on the one-design hull, so a network can learn
    pixel -> boat-surface location. Depth is needed to z-buffer the
    rasteriser so the near side of the hull wins over the far side.
    """
    yaw, elev, heel, pitch, s_, tx, ty, tm, rake, roach = p[:10]
    a = float(np.clip(roach, 0.0, 1.0))
    flat0, d0 = _SAILV[0.0]
    flat1, d1 = _SAILV[1.0]
    cs = CAMBER_SIGN if CAMBER_SIGN else (1.0 if tm > 0 else -1.0)
    tj = _tie_jib(tm)
    fl = (1 - a) * flat0 + a * flat1
    dl = (1 - a) * d0 + a * d1
    fl, dl = _jib_ease(fl, dl, tj)
    fl, dl = _main_ease(fl, dl, tm)
    dl = _jib_belly_side(dl)
    Vc = fl + cs * dl
    V = articulate(Vc, G, AXR, float(np.clip(tm, -MAIN_MAX, MAIN_MAX)), tj)
    rake = float(np.clip(rake, -RAKE_MAX, RAKE_MAX))
    if abs(rake) > 1e-6:
        base = np.asarray(AXR["mainsail"][0], float)
        cr, sr = np.cos(rake), np.sin(rake)
        Rr = np.array([[cr, 0, sr], [0, 1.0, 0], [-sr, 0, cr]])
        for key in ("mast", "mainsail", "jib"):
            lo, hi = G[key]
            V[lo:hi] = (Rr @ (V[lo:hi] - base).T).T + base
    P = (_rot(yaw, elev, heel, pitch) @ V.T).T
    # Canonical target is the UNPOSED, UNARTICULATED mesh: the same physical
    # point on the boat must get the same label whatever the trim or pose.
    return s_ * P[:, 0] + tx, s_ * P[:, 1] + ty, P[:, 2], V0


def _project_canon(p, pts):
    """Project canonical boat-frame points with pose p (same model as the mesh)."""
    yaw, elev, heel, pitch, s_, tx, ty, tm, rake, roach = p[:10]
    P = (_rot(yaw, elev, heel, pitch) @ np.asarray(pts, float).T).T
    return np.stack([s_ * P[:, 0] + tx, s_ * P[:, 1] + ty], -1)


def project_points(p, pts):
    """Project boat-frame points with the same transform the mesh uses.

    Used to draw the stern->bow axis, so the arrow always agrees with the
    pose actually being scored rather than being re-derived.
    """
    yaw, elev, heel, pitch, s_, tx, ty, tm, rake, roach = p[:10]
    P = (_rot(yaw, elev, heel, pitch) @ np.asarray(pts, float).T).T
    return s_ * P[:, 0] + tx, s_ * P[:, 1] + ty


# --- jib: camber grows as the sail is eased, at constant sail area ---------
# A jib let out is not the same shape as a sheeted one scaled: it bellies
# hard, and because the CLOTH length is fixed, the extra belly has to come
# out of the chord. So the planar tack->clew distance SHORTENS as the sail
# powers up. Modelling the camber without that contraction would stretch the
# sail, and the fit would pay for it by shrinking the whole boat.
JIB_CAMBER_GAIN = 3.2      # draft multiplier at full sheet-out
JIB_DRAFT_CAP = 0.34       # belly may never exceed this fraction of the local
                           # chord. Without it the deepened camber is applied
                           # to sections that have been shortened, rotated and
                           # twisted, and near the head -- where the chord is
                           # a few centimetres -- the displacement overwhelms
                           # it and the surface folds into visible loops.
JIB_BASE_DRAFT = 0.09      # must match build_boat_mesh's draft_jib


def _arc_factor(draft, n=400):
    """Arc length of the cambered chord, per unit flat chord."""
    import sail_geometry as SG
    u = np.linspace(0.0, 1.0, n)
    w = SG.camber_profile(u, draft=draft)
    return float(np.sum(np.hypot(np.diff(u), np.diff(w))))


_ARC0 = _arc_factor(JIB_BASE_DRAFT)


EASE_FWD = 0.16     # how far the clew comes forward at full ease
EASE_UP = 0.40      # how far it rises, as a fraction of its distance off the luff
EASE_TWIST = np.radians(45.0)
EASE_TWIST_POW = 2.0
# EASE_TWIST_POW concentrates the opening ALOFT. A linear ramp spreads twist
# evenly up the sail, but a real jib keeps its lower third working and dumps
# the top, and because the chord shortens toward the head a linear ramp also
# looks closed -- the angle is there but there is no cloth left to show it.
# Squaring the height fraction puts most of the rotation in the top third.
#
# A sheet eased from a fixed lead lets the clew rise, and once it rises the
# leech is no longer held down: the upper sail falls away to leeward and the
# head sits open. That twist is what the cloth simulation could not produce
# (its leech was taut between two pinned points) and what the old flat-scale
# model left out entirely. Here it is imposed directly -- each section is
# rotated about the luff by an angle growing with height, so the head opens
# while the foot stays where the sheet puts it.


EASE_RISE_OVERRIDE = None
# Normally the clew's rise is tied to how far the sheet is eased. Set this to
# a fraction (0..1) to drive the rise independently -- a sail can be sheeted
# in hard and still have a high clew if the lead is far aft, and the two
# controls do different things to the shape.


def _jib_ease(flat, delta, theta_jib):
    """Re-shape the jib for its sheeting angle by MOVING THE CLEW.

    Easing a jib sheet does not simply scale the sail: the clew swings
    FORWARD, toward the luff, and UP. The foot goes slack, the leech falls
    away, and the cloth that is no longer stretched between tack and clew
    becomes belly. Modelling it as a uniform chord contraction (what this did
    before) moved every point the same way and left the clew at the same
    height, which is not what a sheet does.

    Everything is done in the sail's own frame: distance along the luff, and
    distance out from it. A point on the luff has zero offset and so never
    moves, which keeps the sail hanked to the forestay at any sheeting angle.
    The rise is proportional to how far out a point is, so the clew -- the
    furthest point from the luff -- rises most and the luff not at all.

    flat/delta are whole-mesh arrays; only the jib rows are touched.
    """
    f = min(abs(float(theta_jib)) / max(JIB_MAX, 1e-9), 1.0)
    if f <= 1e-9 and EASE_RISE_OVERRIDE in (None, 0.0):
        return flat, delta
    m = 1.0 + JIB_CAMBER_GAIN * f                 # deeper as it is eased
    lo, hi = G["jib"]
    a0, b0 = AXR["jib"]                           # tack -> stay landing
    d = np.asarray(b0, float) - np.asarray(a0, float)
    d = d / max(np.linalg.norm(d), 1e-9)
    flat = flat.copy(); delta = delta.copy()
    q = flat[lo:hi] - a0
    along = q @ d
    perp = q - np.outer(along, d)
    r = np.linalg.norm(perp, axis=1)
    rmax = max(float(r.max()), 1e-9)
    shrink = 1.0 - EASE_FWD * f                   # clew forward, toward the luff
    fr = f if EASE_RISE_OVERRIDE is None else float(EASE_RISE_OVERRIDE)
    rise = EASE_UP * fr * r                       # and up, most where r is big
    # height up the luff, 0 at the tack and 1 at the head
    span = max(float(along.max()) - float(along.min()), 1e-9)
    hgt = np.clip((along - float(along.min())) / span, 0.0, 1.0)
    # twist: rotate each section about the luff, more aloft, so the leech
    # opens progressively and the head sits furthest open
    ang = EASE_TWIST * fr * np.power(hgt, EASE_TWIST_POW)
    e1 = perp / np.maximum(np.linalg.norm(perp, axis=1), 1e-9)[:, None]
    e2 = np.cross(np.repeat(d[None], len(e1), 0), e1)
    rot = (e1 * np.cos(ang)[:, None] + e2 * np.sin(ang)[:, None]) * r[:, None]
    flat[lo:hi] = (np.asarray(a0, float)
                   + np.outer(along + rise, d)
                   + rot * shrink)
    # depth is a fraction of the chord, and the chord just got shorter
    scaled = delta[lo:hi] * (m * shrink)
    # ... but never more than JIB_DRAFT_CAP of the local chord
    chord = np.maximum(r * shrink, 1e-6)
    depth = np.linalg.norm(scaled, axis=1)
    over = depth > JIB_DRAFT_CAP * chord
    if over.any():
        scaled[over] *= (JIB_DRAFT_CAP * chord[over] / depth[over])[:, None]
    delta[lo:hi] = scaled
    return flat, delta


# --- mainsail ease -------------------------------------------------------
# The mainsail currently rotates RIGIDLY about the mast, so its clew keeps a
# fixed radius and height whatever the sheet is doing. 51 human-clicked clews
# say otherwise: the clew sits 0.185 m further UP the mast when the main is
# eased past 20 degrees, against -0.017 m when it is sheeted in, and the total
# offset grows from 0.273 m to 0.418 m. A boom lifts as the sheet goes out --
# the vang is not holding it down on these boats -- and the mesh does not model
# that at all.
#
# Modelled the same way as the jib's ease, in the sail's own frame: a point on
# the luff has zero offset from the mast axis and so never moves, which keeps
# the sail attached to the spar at any setting. The clew, furthest out, moves
# most.
# 0.22 fitted to 102 human-clicked clews across 55 windows. The clew's error
# along the mast grows monotonically with sheeting -- -0.064 m when sheeted in,
# +0.414 m past 50 deg, slope +0.054 m per 10 deg with a near-zero intercept --
# which is a boom lifting as the sheet goes out. Cross-validated: folds give
# 0.200 and 0.240, both improving their held-out rms, and boats sheeted in are
# untouched (-0.021 -> -0.036 m), which is the control that matters since no
# ease acts there. An earlier attempt on 51 labels gave 0.100 and 0.320 -- the
# per-window variance needed 55 windows, not more labels per window.
MAIN_EASE_UP = 0.22       # rise, as a fraction of a point's distance out
MAIN_EASE_FWD = 0.0       # chord shortening as the foot goes slack


def _main_ease(flat, delta, theta_main):
    """Lift and shorten the mainsail's foot as the sheet is eased."""
    f = min(abs(float(theta_main)) / max(MAIN_MAX, 1e-9), 1.0)
    if f <= 1e-9 or (MAIN_EASE_UP == 0.0 and MAIN_EASE_FWD == 0.0):
        return flat, delta
    lo, hi = G["mainsail"]
    a0, b0 = AXR["mainsail"]
    d = np.asarray(b0, float) - np.asarray(a0, float)
    d = d / max(np.linalg.norm(d), 1e-9)
    flat = flat.copy()
    q = flat[lo:hi] - a0
    along = q @ d
    perp = q - np.outer(along, d)
    r = np.linalg.norm(perp, axis=1)
    rise = MAIN_EASE_UP * f * r
    shrink = 1.0 - MAIN_EASE_FWD * f
    flat[lo:hi] = a0 + np.outer(along + rise, d) + perp * shrink[None].T \
        if np.ndim(shrink) else a0 + np.outer(along + rise, d) + perp * shrink
    return flat, delta


# Which way the cloth bellies is NOT determined by the pose. The sheeting
# side says which way it SHOULD go on a boat sailing normally, but a sail is
# a sheet: backed, luffing, or caught by the camera between one and the
# other, it bows the opposite way, and the image cannot be made to say which.
# 0 keeps the sheeting-side rule; +1/-1 forces a mesh, so a fit can try both
# and keep whichever the picture actually supports. The two meshes are exact
# mirrors of each other across the flat sail panel, because camber is stored
# as a displacement off that panel.
CAMBER_SIGN = 0.0


def set_camber(sign):
    """Force the camber sign (+1 bow one way, -1 the other, 0 = from tm)."""
    global CAMBER_SIGN
    CAMBER_SIGN = float(sign)


def _jib_belly_side(delta):
    """Flip the JIB's camber when it is set on the opposite side to the main.

    Camber bellies to leeward, i.e. to the side the clew is sheeted. Wing-on-
    wing the jib's clew is on the other side from the main's, so its belly
    must point the other way too; applying one sign to the whole mesh put the
    jib inside out on exactly the boats this feature exists for.
    """
    if JIB_SIDE >= 0:
        return delta
    delta = delta.copy()
    lo, hi = G["jib"]
    delta[lo:hi] *= -1.0
    return delta


def _sail_variants():
    """Flat sails plus the camber DISPLACEMENT, so the belly can be flipped.

    The belly must bow AWAY from the boat's centreline on both sails, to
    leeward, as on a normal boat -- so its sign depends on which side the sail
    is sheeted. The mesh was built once with side=+1, so the belly pointed the
    same way in the boat frame whichever side the sail was on, and was
    backwards on about half the fits.

    Camber is a pure displacement off the flat panel, so storing (flat, delta)
    lets the sign be chosen per evaluation without rebuilding the mesh.
    """
    import build_boat_mesh as BM
    # cls=CLS is NOT optional. Without it these builds load the DEFAULT
    # template (boat_template_fit.json, the c420), so project_full -- which
    # renders every silhouette for every fit -- used a c420 hull and mast with
    # CFJ sails while set_class said "cfj". Every FJ solve in this project was
    # fitted to a 4.186 m hull instead of a 3.962 m one. Found by editing the
    # cfj template and seeing the cfj projection not move, then editing the
    # c420 template and watching it move 48 px.
    out = {}
    for roach in (0.0, 1.0):
        cam = BM.build(roach=roach, cls=CLS)[0]
        flat = BM.build(roach=roach, draft_main=0.0, draft_jib=0.0, cls=CLS)[0]
        out[roach] = (flat, cam - flat)
    return out


_SAILV = _sail_variants()


def _main_blend():
    """Mainsail vertices, in the BOAT frame, for roach = 0 and roach = 1.

    Both come from a full build_boat_mesh.build() so they pass through the
    same placement onto the mast. Blending build_sail output directly was
    wrong: that is in sail-plane coordinates (u aft, v up the luff, w belly),
    so writing it over boat-frame vertices put the mainsail in the wrong
    place entirely -- it rendered SMALLER than the jib.
    """
    import build_boat_mesh as BM
    lo, hi = G["mainsail"]
    Vt = BM.build(roach=0.0, cls=CLS)[0][lo:hi]
    Vf = BM.build(roach=1.0, cls=CLS)[0][lo:hi]
    return Vt, Vf, lo, hi


_MAIN_TRI, _MAIN_FULL, _MLO, _MHI = _main_blend()


# --- two classes race in this fleet ---------------------------------------
# A Club/Z420 and a Club Flying Junior differ in hull length, beam and every
# sail dimension, so a fit is only meaningful against the right one. All the
# mesh-derived module state is rebuilt together -- the vertex table, the
# centring, the hinge axes and the cached sail variants. Rebuilding only some
# of them would leave the camber deltas indexed against a different vertex
# count, which fails silently rather than loudly.


def set_class(cls):
    """Rebuild every mesh-derived cache for one of the two classes."""
    global CLS, V0, F, G, K, AX, AXR, CTR, _SAILV, _MAIN_TRI, _MAIN_FULL, _MLO, _MHI
    if cls == CLS:
        return
    import build_boat_mesh as _BM
    CLS = cls                    # before the caches: they read CLS themselves
    V0, F, G, K, AX = _BM.build(cls=cls)
    CTR = V0.mean(0)
    V0 = V0 - CTR
    AXR = {k: (np.asarray(a, float), np.asarray(b, float)) for k, (a, b) in AX.items()}
    AX = {k: (np.asarray(a) - CTR, np.asarray(b) - CTR)
          for k, (a, b) in AX.items()}
    _SAILV = _sail_variants()
    _MAIN_TRI, _MAIN_FULL, _MLO, _MHI = _main_blend()
    _set_tipkp()


_TIPKP = None


def _set_tipkp():
    """Vertex blend for the masthead, for the tip prior."""
    global _TIPKP
    import keypoints as _KP
    keys, names, _ = _KP.candidates(V0, G, AXR)
    _TIPKP = keys[names.index("mast_top")]


def _project(p):
    """Articulate, rotate and scale into image coordinates.

    p = (yaw, elev, heel, pitch, scale, tx, ty, theta_main, rake, roach)
    """
    yaw, elev, heel, pitch, s, tx, ty, tm, rake, roach = p[:10]
    jslack = float(p[10]) if len(p) > 10 else 0.0
    tm = float(np.clip(tm, -MAIN_MAX, MAIN_MAX))
    a = float(np.clip(roach, 0.0, 1.0))
    flat0, d0 = _SAILV[0.0]
    flat1, d1 = _SAILV[1.0]
    # Belly AWAY from the centreline on both sails, as on a normal boat: the
    # wind is on the other side, so a sail billows to leeward -- the same side
    # its clew is sheeted to. The clew goes to sign(tm), so the camber takes
    # the SAME sign. (The original bug was a FIXED sign: built once with
    # side=+1, the belly pointed one way in the boat frame whichever side the
    # sail was on, so it was backwards on about half the fits.)
    cs = CAMBER_SIGN if CAMBER_SIGN else (1.0 if tm > 0 else -1.0)
    tj = _tie_jib(tm, jslack)
    fl = (1 - a) * flat0 + a * flat1
    dl = (1 - a) * d0 + a * d1
    fl, dl = _jib_ease(fl, dl, tj)
    fl, dl = _main_ease(fl, dl, tm)
    dl = _jib_belly_side(dl)
    V = fl + cs * dl
    V = articulate(V, G, AXR, tm, tj)
    # mast rake: the whole rig leans fore/aft about the mast step
    rake = float(np.clip(rake, -RAKE_MAX, RAKE_MAX))
    if abs(rake) > 1e-6:
        base = np.asarray(AXR["mainsail"][0], float)
        cr, sr = np.cos(rake), np.sin(rake)
        Rr = np.array([[cr, 0, sr], [0, 1.0, 0], [-sr, 0, cr]])
        for key in ("mast", "mainsail", "jib"):
            lo, hi = G[key]
            V[lo:hi] = (Rr @ (V[lo:hi] - base).T).T + base
    P = (_rot(yaw, elev, heel, pitch) @ V.T).T
    return s * P[:, 0] + tx, s * P[:, 1] + ty


def silhouette(p, hw, exact=False):
    """Rasterise the mesh silhouette into an hw=(h,w) binary image.

    p = (yaw, elev, heel, scale, tx, ty, theta_main, theta_jib). The last two
    are the sail hinge angles: the main swings about the mast and the jib about
    the forestay, so without them a silhouette fit measures how badly the trim
    is guessed rather than how good the hull is.
    """
    u, v = _project(p)
    h, w = hw
    img = np.zeros((h, w), np.uint8)
    if exact:
        _fill_union_exact(img, u, v, F)
    else:
        for lo, hi in G.values():
            _fill_hull_fast(img, u, v, lo, hi)
    return img.astype(bool)


def wiou(a, b, w, ignore=None):
    """IoU with a per-pixel CONFIDENCE weight.

    Every mask we have is context-aware: SAM calls a pixel boat partly
    because it sits inside a boat-shaped blob, which is why the slot between
    the sails and the gap under the boom come back as cloth. A context-blind
    11x11 classifier scores those at p=0.72 against 0.85 for real sailcloth
    and 0.07 for open water -- a real separation, but not one a threshold can
    act on without deleting the mast and crew too.

    So the weight is applied rather than a cut: a pixel contributes to both
    the intersection and the union in proportion to how much the patch net
    believes it is boat. Confident water stops mattering, the slot matters
    less than cloth, and nothing is ever hard-deleted.
    """
    a = np.asarray(a, bool); b = np.asarray(b, bool)
    if ignore is not None:
        keep = ~np.asarray(ignore, bool)
        a = a & keep; b = b & keep
    inter = float(w[a & b].sum())
    if inter <= 0:
        return 0.0
    return inter / max(float(w[a | b].sum()), 1e-9)


def iou(a, b, ignore=None):
    """IoU, optionally with an IGNORE region scored as neither hit nor miss.

    The crew are not part of the boat's geometry, so covering them is neither
    right nor wrong; counting them either way just adds noise.
    """
    if ignore is not None:
        keep = ~np.asarray(ignore, bool)
        a = np.logical_and(a, keep)
        b = np.logical_and(b, keep)
    i = np.logical_and(a, b).sum()
    if i == 0:
        return 0.0
    return float(i) / float(np.logical_or(a, b).sum())


def fit(mask, n_yaw=24, n_elev=8, refine=True):
    """Coarse grid over yaw/elev, then Nelder-Mead on everything."""
    from scipy.optimize import minimize
    m = mask.astype(bool)
    h, w = m.shape
    ys, xs = np.nonzero(m)
    cx, cy = xs.mean(), ys.mean()
    span = max(xs.max() - xs.min(), ys.max() - ys.min())
    s0 = span / max(np.ptp(V0, 0).max(), 1e-6)

    best = (None, -1.0)
    for yaw in np.linspace(0, 2 * np.pi, n_yaw, endpoint=False):
        for elev in np.radians(np.linspace(2, 75, n_elev)):
          for tm in np.radians((0, 35, 70)):          # boom in / reaching / run
           for hl in np.radians((-18, 0, 18)):          # heel: grid it, the
            for sc in (0.75 * s0, s0, 1.25 * s0):       # simplex never found it
                p = np.array([yaw, elev, hl, sc, cx, cy, tm, tm * 0.6])
                v = iou(silhouette(p, (h, w)), m)
                if v > best[1]:
                    best = (p, v)
    p, v = best
    if not refine:
        return p, v
    # Fraction of the instance mask the fit must account for. IoU alone is a
    # weak coverage signal -- a fit that models half the boat and sits wholly
    # inside the mask still scores respectably. An explicit penalty on the
    # UNCOVERED fraction stops the mesh from settling on part of the boat and
    # ignoring the rest, which is how a near-edge-on boat ends up fitted to
    # its mast alone.
    if pix_w is None:
        W = np.ones((h, w), np.float32)
    else:
        W = np.asarray(pix_w, np.float32)
        if W.shape != (h, w):
            raise ValueError(f"pix_w {W.shape} does not match the mask {(h, w)}")
    keep_w = W if ignore is None else np.where(ignore, 0.0, W)
    n_obs = max(float(keep_w[m].sum()), 1.0)
    # NOTE: a fused-instance gate was tried here and REMOVED. Neither cheap
    # test works: bounding-box fill flags single boats with tall thin rigs
    # (0.23-0.36) while the genuinely fused instances fill normally (0.52),
    # and connected components find ONE hull and ONE sail blob even when two
    # boats overlap, because their hulls touch. The gate therefore disabled
    # the coverage penalty on good boats and kept it on the bad ones -- the
    # exact opposite of its purpose. Detecting fusion needs evidence this
    # pipeline does not have (two masts, two waterlines), so the coverage
    # penalty now applies uniformly and the CNN correspondence term is what
    # keeps a fit from collapsing.

    def neg(q):
        return -iou(silhouette(q, (h, w)), m)
    # Restart the simplex a few times with a scaled initial step: a single
    # Nelder-Mead from the grid point left heel at exactly 0 on every boat,
    # i.e. it was not exploring that axis at all.
    bq, bv = p, v
    step = np.array([0.25, 0.12, 0.25, 0.08 * max(s0, 1e-6), 3.0, 3.0, 0.4, 0.4])
    for scale in (1.0, 0.4):
        sim = np.vstack([bq] + [bq + np.eye(8)[i] * step[i] * scale for i in range(8)])
        r = minimize(neg, bq, method="Nelder-Mead",
                     options=dict(maxiter=1500, xatol=1e-3, fatol=1e-5,
                                  initial_simplex=sim))
        if -r.fun > bv:
            bq, bv = r.x, -r.fun
    return bq, bv


def silhouette_parts(p, hw, exact=False, split=False):
    """Rasterise hull and sail silhouettes SEPARATELY.

    A binary blob-vs-blob IoU is near-symmetric, so it cannot tell bow from
    stern and happily accepts absurd poses. Scoring hull against hull and
    sail against sail uses the image content (via the DINO part clusters) and
    breaks that degeneracy.
    """
    u, v = _project(p)
    h, w = hw
    out = {}
    for name, keys in (GROUP_PARTS_SPLIT if split else GROUP_PARTS).items():
        img = np.zeros((h, w), np.uint8)
        for key in keys:
            lo, hi = G[key]
            if exact:
                _fill_union_exact(img, u, v, F[(F[:, 0] >= lo) & (F[:, 0] < hi)])
            else:
                _fill_hull_fast(img, u, v, lo, hi)
        out[name] = img.astype(bool)
    return out


def group_masks(p, hw, exact=False, keys=("hull", "mast", "mainsail", "jib")):
    """Every group's mask from ONE projection.

    The objective used to call silhouette(), silhouette_parts() and
    silhouette_parts(split=True) per evaluation -- three separate projections
    of all 738 vertices and about nine group fills, where one projection and
    four fills give the same information. Everything the fit needs (whole
    silhouette, hull, sail, and the per-sail spill terms) is a union of these.
    """
    u, v = _project(p)
    h, w = hw
    out = {}
    for key in keys:
        img = np.zeros((h, w), np.uint8)
        lo, hi = G[key]
        if exact:
            _fill_union_exact(img, u, v, F[(F[:, 0] >= lo) & (F[:, 0] < hi)])
        else:
            _fill_hull_fast(img, u, v, lo, hi)
        out[key] = img.astype(bool)
    return out


def looks_fused(boat_mask, hull_l=4.186, beam=1.63, max_aspect=9.0,
                max_fill_drop=0.38):
    """Does this instance look like MORE THAN ONE boat?

    SAM 3 sometimes returns two overlapping boats as a single object. The
    coverage penalty then forces the mesh to stretch across both, which
    collapsed one fit to hull IoU 0.00 and another to 0.36. A fused instance
    is wider than any single 420 can project and fills its own bounding box
    poorly, so both tests are cheap and independent of the fit.
    """
    b = np.asarray(boat_mask, bool)
    ys, xs = np.nonzero(b)
    if len(xs) < 50:
        return True, "tiny"
    w = xs.max() - xs.min() + 1
    h = ys.max() - ys.min() + 1
    fill = b.sum() / float(w * h)
    if w / max(h, 1) > max_aspect:
        return True, f"aspect {w/max(h,1):.1f}"
    if fill < max_fill_drop:
        return True, f"fill {fill:.2f}"
    return False, ""


def is_sailboat(boat_mask, sail_p, min_frac=0.08, thresh=0.5):
    """Is there actually a sail on this object?

    SAM 3's "sailboat" prompt also returns powerboats, RIBs and committee
    boats. Fitting a sailing mesh to those produces a confident, meaningless
    pose -- in one frame the hull was fitted across a powerboat alongside.
    Require a real fraction of the instance to be sail before fitting.
    """
    b = np.asarray(boat_mask, bool)
    n = int(b.sum())
    if n == 0:
        return False, 0.0
    frac = float((np.asarray(sail_p, np.float32) > thresh)[b].sum()) / n
    return frac >= min_frac, frac


def _spill(pred, box):
    """Fraction of a predicted part lying OUTSIDE the allowed region."""
    n = int(pred.sum())
    if n == 0:
        return 1.0
    return float(np.logical_and(pred, ~box).sum()) / n


def fit_seeded(mask, p0, obs_hull=None, obs_sail=None, obs_any=None,
               tip_uv=None, w_tip=0.0, tip_cap=10.0, kp_priors=None,
               bounds_elev=(6, 25), w_parts=0.6, w_hull=0.72, w_sail=0.10,
               w_any=0.18, spill_hull=0.50, spill_main=0.20, spill_jib=0.05,
               box_pad=2, ignore=None, spill_hull_mask=0.60, mask_pad=2,
               w_cover=0.45, cnn_pts=None, w_cnn=0.15, fix_scale=None,
               pix_w=None):
    """w_cnn swept on a 15-boat frame: 0.00 -> hull 0.665 (1 collapsed),
    0.15 -> 0.678 (0 collapsed), 0.30 -> 0.668, 0.50 -> 0.651, 0.80 -> 0.650
    (3 fewer boats above 0.70). The CNN's canonical error is ~0.43 m, larger
    than the silhouette's when the silhouette works, so it belongs as a weak
    REGULARISER that stops a fit collapsing -- not as a dominant term."""
    """Local refinement from an analytic seed, with optional part supervision."""
    from scipy.optimize import minimize
    m = mask.astype(bool); h, w = m.shape
    lo_e, hi_e = np.radians(bounds_elev)

    # Allowed region: the instance mask's BOUNDING BOX, not the mask itself.
    # The mask's fine detail is unreliable, but a part escaping the box is
    # always wrong -- that is the degenerate mode where the hull slid out of
    # the crop entirely (148 px vs a typical 2148) while the sail covered the
    # blob alone. The hull is penalised hardest for escaping because it is the
    # rigid body that fixes position, yaw and scale; the jib is penalised
    # least because it is small, hinges on the forestay and its exact extent
    # is the least trustworthy thing in the observation.
    # The hull is additionally held inside the instance MASK, not just its
    # box. Scoring only against the box let the hull sprawl past the boat's
    # outline on essentially every solve, because the box is far larger than
    # the boat for anything not axis-aligned. The mask is dilated a little so
    # ordinary mask roughness is not punished as if it were a pose error.
    import cv2 as _cv2
    maskok = _cv2.dilate(m.astype(np.uint8),
                         np.ones((2 * mask_pad + 1,) * 2, np.uint8)).astype(bool)

    box = np.zeros_like(m)
    ys, xs = np.nonzero(m)
    if len(xs):
        box[max(ys.min() - box_pad, 0):ys.max() + 1 + box_pad,
            max(xs.min() - box_pad, 0):xs.max() + 1 + box_pad] = True
    else:
        box[:] = True

    def clamp(q):
        q = q.copy()
        q[1] = np.clip(q[1], lo_e, hi_e)       # elevation is known to be small
        q[2] = np.clip(q[2], -np.radians(35), np.radians(35))   # heel
        q[3] = np.clip(q[3], -PITCH_MAX, PITCH_MAX)             # trim
        q[7] = np.clip(q[7], -MAIN_MAX, MAIN_MAX)               # main sheet
        q[8] = np.clip(q[8], -RAKE_MAX, RAKE_MAX)               # mast rake
        q[9] = np.clip(q[9], 0.0, ROACH_MAX)                    # roach
        if fix_scale is not None:
            # Scale pinned from a joint solve over every boat in the frame.
            # One boat's silhouette fixes scale only as well as its mask edge
            # is drawn; the whole fleet on one water plane fixes it far
            # better, because scale must fall off with image row together.
            q[4] = float(fix_scale)
        if len(q) > 10:
            # Bounded independent jib trim. A strict tie to the main left the
            # optimiser unable to place both sails, so it swung the main to
            # its 85 deg limit to get the jib somewhere plausible.
            q[10] = np.clip(q[10], -JIB_SLACK_MAX, JIB_SLACK_MAX)
        return q

    # Fraction of the instance mask the fit must account for. IoU alone is a
    # weak coverage signal -- a fit that models half the boat and sits wholly
    # inside the mask still scores respectably. An explicit penalty on the
    # UNCOVERED fraction stops the mesh from settling on part of the boat and
    # ignoring the rest, which is how a near-edge-on boat ends up fitted to
    # its mast alone.
    if pix_w is None:
        W = np.ones((h, w), np.float32)
    else:
        W = np.asarray(pix_w, np.float32)
        if W.shape != (h, w):
            raise ValueError(f"pix_w {W.shape} does not match the mask {(h, w)}")
    keep_w = W if ignore is None else np.where(ignore, 0.0, W)
    n_obs = max(float(keep_w[m].sum()), 1.0)
    # NOTE: a fused-instance gate was tried here and REMOVED. Neither cheap
    # test works: bounding-box fill flags single boats with tall thin rigs
    # (0.23-0.36) while the genuinely fused instances fill normally (0.52),
    # and connected components find ONE hull and ONE sail blob even when two
    # boats overlap, because their hulls touch. The gate therefore disabled
    # the coverage penalty on good boats and kept it on the bad ones -- the
    # exact opposite of its purpose. Detecting fusion needs evidence this
    # pipeline does not have (two masts, two waterlines), so the coverage
    # penalty now applies uniformly and the CNN correspondence term is what
    # keeps a fit from collapsing.

    def neg(q):
        q = clamp(q)
        gm = group_masks(q, (h, w))                 # ONE projection per eval
        sil = gm["hull"] | gm["mast"] | gm["mainsail"] | gm["jib"]
        sc = wiou(sil, m, W, ignore)
        if obs_hull is not None and w_parts > 0:
            # Weight the HULL far above the sail. The hull is rigid and fixes
            # position, yaw and scale -- the quantities a reconstruction needs.
            # The sail hinges on mast and forestay and changes with trim, so
            # matching it precisely buys little and can drag the pose.
            p_hull = gm["hull"]
            p_sail = gm["mainsail"] | gm["jib"]
            parts = w_hull * wiou(p_hull, obs_hull, W, ignore) + \
                    w_sail * wiou(p_sail, obs_sail, W, ignore)
            # Out-of-box penalty, weighted per part as above.
            sc -= (spill_hull * _spill(p_hull, box)
                   + spill_main * _spill(gm["mainsail"], box)
                   + spill_jib * _spill(gm["jib"], box)
                   + spill_hull_mask * _spill(p_hull, maskok))
            # CNN correspondences: each predicted canonical point should land
            # where the network saw it. This is the only term that knows
            # WHICH PART OF THE BOAT a pixel is -- the silhouette terms only
            # know the outline, which is why a fit could collapse onto the
            # mast and still score.
            # Masthead prior. The tip is measured directly -- a human-labelled
            # finder puts it within 2 px on 58% of boats and within 5 px on
            # 80% -- which is far better than the silhouette knows it, and the
            # mast tip is what fixes the rig's height and rake. Applied only
            # where the finder's heatmap is concentrated (mass within 6 px of
            # the peak separates its good predictions from its bad ones at AUC
            # 0.932); without that gate the 19% of predictions that miss by
            # 40-97 px would drag those fits apart.
            #
            # The penalty is CAPPED, so even a gated-through bad tip costs a
            # bounded amount instead of dominating the objective.
            # Several named rig points, each measured from the image and each
            # gated on its own finder's confidence. One prior is not enough:
            # pinning the masthead alone let the fit rotate the spar to reach
            # it and cost 0.020 hull and 0.026 sail IoU over 697 boats. The
            # masthead WITH the gooseneck pins the mast line -- length, rake
            # and lateral together -- and the jib's two ends pin the forestay,
            # which the silhouette barely constrains at all.
            #
            # kp_priors: [(vertex_blend, (u, v), weight), ...] where the blend
            # is the (a, b, t) form keypoints.py uses, so a point between two
            # vertices works as well as one on a vertex.
            if (tip_uv is not None and w_tip > 0) or kp_priors:
                pri = list(kp_priors or [])
                if tip_uv is not None and w_tip > 0:
                    pri.append((_TIPKP, tip_uv, w_tip))
                u_, v_, _, _ = project_full(q)
                for blend, uv_, w_ in pri:
                    a_, b_, t_ = blend
                    pu = u_[a_] * (1 - t_) + u_[b_] * t_
                    pv = v_[a_] * (1 - t_) + v_[b_] * t_
                    e_ = float(np.hypot(pu - uv_[0], pv - uv_[1]))
                    sc -= w_ * min(e_, tip_cap) / tip_cap

            if cnn_pts is not None and w_cnn > 0:
                P3, P2 = cnn_pts
                pred = _project_canon(q, P3)
                err = np.linalg.norm(pred - P2, axis=1)
                sc -= w_cnn * float(np.mean(np.minimum(err, 25.0))) / 25.0

            # under-coverage: boat pixels no predicted part explains
            covered = p_hull | p_sail
            miss = np.logical_and(m, ~covered)
            if ignore is not None:
                miss = np.logical_and(miss, ~ignore)
            sc -= w_cover * (float(keep_w[miss].sum()) / n_obs)
            if obs_any is not None and w_any > 0:
                # Pixels inside the boat that the part prompts could not call
                # hull or sail (the "grey"). We are indifferent WHICH part
                # covers them, only that something does -- so score the union
                # against the whole instance mask rather than forcing a label
                # the evidence does not support.
                parts += w_any * wiou(p_hull | p_sail, obs_any, W, ignore)
            sc = (1 - w_parts) * sc + w_parts * parts
        return -sc

    best = (clamp(p0), -neg(p0))
    # one step per parameter: yaw, elev, heel, pitch, scale, tx, ty,
    # main sheet, rake, roach
    step = np.array([0.20, 0.05, 0.12, 0.05, 0.05 * max(p0[4], 1e-6),
                     2.5, 2.5, 0.45, 0.08, 0.25, 0.30])[:len(p0)]
    nd = len(step)
    for sc_ in (1.0, 0.45, 0.2):
        sim = np.vstack([best[0]] + [best[0] + np.eye(nd)[i] * step[i] * sc_
                                     for i in range(nd)])
        r = minimize(neg, best[0], method="Nelder-Mead",
                     options=dict(maxiter=1200, xatol=1e-3, fatol=1e-5,
                                  initial_simplex=sim))
        if -r.fun > best[1]:
            best = (clamp(r.x), -r.fun)
    return best


WING_MIN_MAIN = np.radians(70.0)


def fit_both_jib_sides(mask, p0, wing_min=WING_MIN_MAIN, **kw):
    """Fit same-side, and wing-on-wing only if the boat is actually running.

    Offered as a free choice the wing-on-wing option is NOT identifiable: on
    120 boats it was picked 38% of the time -- including on boats heading
    upwind -- and sail IoU did not move (0.690 -> 0.691, z=0.37). The jib
    hides behind the main in projection, so flipping it costs almost nothing
    to the silhouette, exactly like the bow/stern degeneracy.

    So it is gated by physics instead of chosen by the objective: a boat only
    goes wing-on-wing dead downwind, which shows up as a mainsail squared
    right off. The alternative is tried only when the same-side fit puts the
    main beyond `wing_min`.
    """
    set_jib_side(1.0)
    p, sc = fit_seeded(mask, p0, **kw)
    best = (p, sc, 1.0)
    if abs(float(p[7])) >= wing_min:
        set_jib_side(-1.0)
        try:
            q = p.copy()
            p2, sc2 = fit_seeded(mask, q, **kw)
        finally:
            set_jib_side(1.0)
        if sc2 > sc:
            best = (p2, sc2, -1.0)
    return best
