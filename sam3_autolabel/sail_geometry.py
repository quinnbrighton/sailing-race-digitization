"""Cambered 3D sails for the canonical 420, from the class measurement rules.

The sails used to be single flat triangles with hand-placed vertices (the clew
sat at an invented `base + 2.30`), which made the mainsail 6.05 m^2 against a
class 7.4 m^2 -- about 19% undersized -- and gave the silhouette fit no way to
represent a sail's real outline.

Two things are wrong with a flat triangle. First, a 420 main is defined by its
LEECH and a set of CROSS WIDTHS, not by a foot and a hoist: the roach makes it
wider aloft than a triangle, and the quarter width (2130 mm) actually exceeds
the foot (1920 mm). Second, a working sail has belly. A cambered surface's
outline depends on which side it is seen from, so a flat panel cannot match a
silhouette except edge-on, and any fit would absorb the error into pose.

Dimensions are the International 420 class rules (2017, G.3.3 mainsail and the
jib section). Club 420 sails are close but the class rules defer to the
official sailmaker and publish no table; the jib there is slightly smaller
(luff 3378 vs 3500). Areas are reported by the self-checks below so the choice
stays visible rather than buried.

Sail-plane coordinates used here: u along the chord aft from the luff, v up the
luff from the tack, w out of the sail plane (the belly). The caller maps these
onto the mast/forestay.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator

# --- International 420 class rules, millimetres -------------------------
# --- two classes race in this fleet --------------------------------------
# The footage is a college regatta with Club/Z420s (Brown's own sails, the
# "B" and the BROWN wordmark) AND Zim Club Flying Juniors (the Zim logo).
# They are different boats, not different sailmakers, and a trace taken from
# an FJ was previously applied to the 420 template -- it read +21% on the
# main foot and -5% on hull length, which is the FJ, not a measurement error.
#
# c420: International/Club 420 class rules (2017, G.3.3) -- leech plus cross
#       widths, the convention the ERS measures a main by.
# cfj : Club Flying Junior, from the published sail table (luff 4825, foot
#       2414, leech 5224; jib 3801/1951/3499). The FJ main is given as a
#       three-sided sail, so its cross widths are scaled from the 420's
#       profile on the same foot and hoist -- flagged as derived, not quoted.
CLASSES = ("c420", "cfj")

_MAIN = {
    "c420": {
        "leech": 5400.0,
        "foot": 1920.0,
        "quarter_width": 2130.0,
        "half_width": 1630.0,
        "three_quarter_width": 995.0,
        "upper_width": 480.0,
        "upper_from_head": 600.0,
        "top_width": 115.0,
    },
    "cfj": {
        "leech": 5224.0,
        "foot": 2414.0,
        # The CFJ table publishes only the three sides and the area
        # (64.96 ft^2 = 6.036 m^2). The cross widths below are a straight
        # leech multiplied by 1.040, the single factor that reproduces that
        # area on the published luff of 4825 mm -- so the roach is pinned by
        # a published number rather than guessed. The FJ main is very nearly
        # a triangle, unlike the 420's.
        "quarter_width": 1883.0,
        "half_width": 1255.0,
        "three_quarter_width": 628.0,
        "upper_width": 288.0,
        "upper_from_head": 600.0,
        "top_width": 115.0,
        "hoist": 4825.0,          # published luff; do not solve from the leech
    },
}

_JIB = {
    "c420": {"luff": 3378.0, "leech": 3176.0, "foot": 1625.0},
    "cfj":  {"luff": 3801.0, "leech": 3499.0, "foot": 1951.0},
}

# Bare forestay wire above the jib head.
JIB_HEAD_GAP = 0.5032
# Lift of the foot above the angle the three sides imply. Zero keeps the
# measured triangle; it was set from a trace that turned out to be an FJ.
JIB_FOOT_RISE_DEG = 0.0
# Drop the clew VERTICALLY, keeping how far aft it reaches.
#
# JIB_FOOT_RISE_DEG swings the clew about the tack keeping the foot LENGTH,
# so lowering it that way also drags the clew forward and shortens the sail's
# reach aft. What the footage shows is a clew that sits lower while still
# reaching aft -- the foot is longer and flatter than the class triangle
# implies, which is what a cut foot with hollow does. So this moves v alone
# and lets the foot length follow.
JIB_CLEW_DROP_M = 0.30      # user, 2026-10-21: the clew sits lower than the
                            # class triangle implies -- the foot runs along the
                            # deck. Vertical only, so the sail keeps its aft
                            # reach. The net cannot arbitrate this (its jib IoU
                            # is 0.509 and the jib is mostly hidden behind the
                            # main in these views, so the metric is flat across
                            # the whole sweep); it is an eye call on the rig.

CLS = "c420"
MAIN = dict(_MAIN[CLS])
JIB = dict(_JIB[CLS])


def set_class(cls):
    """Switch the sail table between the two classes in this fleet."""
    global CLS, MAIN, JIB
    if cls not in _MAIN:
        raise ValueError(f"unknown class {cls!r}; expected one of {CLASSES}")
    CLS = cls
    MAIN.clear(); MAIN.update(_MAIN[cls])
    JIB.clear(); JIB.update(_JIB[cls])


def main_width_profile():
    """(height fraction, chord width m) for the mainsail, tack -> head.

    Heights are placed by leech fraction, which is how the rule defines the
    points; the small difference from luff fraction is absorbed when the
    profile is resampled onto the actual hoist.
    """
    m = MAIN
    h = m["leech"]
    pts = [
        (0.0, m["foot"]),
        (0.25, m["quarter_width"]),
        (0.50, m["half_width"]),
        (0.75, m["three_quarter_width"]),
        (1.0 - m["upper_from_head"] / h, m["upper_width"]),
        (1.0, m["top_width"]),
    ]
    f = np.array([p[0] for p in pts])
    w = np.array([p[1] for p in pts]) / 1000.0
    return f, w


# Mainsail planform measured from the footage, Club FJ only (2026-10-20).
#
# Chord width in metres at 14 evenly spaced heights, tack -> head. Learned by
# asking, for every point in the sail's own (span, chord) coordinates, in what
# fraction of boats that point lands inside the observed sail: weak
# perspective is affine, so a chord fraction projects to the same fraction
# between the projected luff and leech, and the sail's coordinates can be
# sampled directly in the image -- including PAST the modelled leech.
#
# Fitted on 315 boats, tested on 185 from held-out windows with the poses
# frozen so only the outline changed: sail IoU 0.7170 -> 0.7270, better on
# 112/185, wilcoxon p = 2e-6. Null test: projecting each boat's sail grid into
# ANOTHER boat's mask drops consistency from 72-92% to 14-33% and it never
# crosses threshold above mid-span, so this is not counting the jib, the mast
# or a neighbouring boat.
#
# Shape: about 0.18 m narrower at the foot and 0.2 m fuller at three-quarter
# height than the straight-leech triangle, i.e. real roach -- between the
# class cross-widths (judged too full by eye, 2026-10-17) and the pure
# triangle that replaced them. Area is up about 6%.
#
# The 420 is NOT covered: these are FJ boats and the widths are absolute
# metres, so the 420 keeps the blended rule profile until the same
# measurement is run on it.
LEARNED_MAIN_WIDTHS = {
    "cfj": [2.2329, 2.1146, 1.9892, 1.8546, 1.7107, 1.5575, 1.4020,
            1.2546, 1.1025, 0.9377, 0.7706, 0.5664, 0.2971, 0.0],
}


def main_profile_learned(cls=None):
    """The measured planform for a class, or None if it has not been measured."""
    w = LEARNED_MAIN_WIDTHS.get(cls or CLS)
    if w is None:
        return None
    w = np.asarray(w, float)
    hs = np.linspace(0.0, 1.0, len(w))

    def prof():
        t = np.linspace(0.0, 1.0, 40)
        return t, np.interp(t, hs, w)
    return prof


def main_profile_blend(a=1.0):
    """Mainsail width profile blended between a pure triangle and the class.

    a = 1 gives the class cross-widths, a = 0 a straight-leech triangle on the
    same foot and hoist. Returns a zero-argument profile function so it drops
    into build_sail unchanged.
    """
    learned = main_profile_learned()
    if learned is not None:
        # The measured planform supersedes the blend for this class; `a` is
        # kept in the signature because build() still passes a roach value,
        # and ignoring it is the point -- the outline is no longer a guess
        # parameterised between two rules.
        return learned
    f, w = main_width_profile()
    foot = w[0]

    def prof():
        t = np.linspace(0.0, 1.0, 40)
        tri = foot * (1 - t)
        cls = _chord_at(f, w, t, curved=True)
        return t, (1 - a) * tri + a * cls
    return prof


def jib_clew():
    """Clew position (u aft, v up) from the three class side lengths.

    The jib is NOT a right triangle: luff 3500, foot 1750 and leech 3200 are
    all given, and assuming a perpendicular foot produced a 3913 mm leech
    against the rule's 3200. Solving the triangle instead lifts the clew above
    the tack, which is how the sail actually sets.
    """
    luff = JIB["luff"] / 1000.0
    foot = JIB["foot"] / 1000.0
    leech = JIB["leech"] / 1000.0
    v = (luff ** 2 + foot ** 2 - leech ** 2) / (2.0 * luff)
    u = float(np.sqrt(max(foot ** 2 - v ** 2, 0.0)))
    if abs(JIB_FOOT_RISE_DEG) > 1e-9:
        # Swing the clew up about the tack, keeping the FOOT length. The
        # leech is then whatever it has to be, so the class leech no longer
        # closes the triangle -- leech_arc() reports the actual value.
        ang = np.arctan2(v, u) + np.radians(JIB_FOOT_RISE_DEG)
        u, v = float(foot * np.cos(ang)), float(foot * np.sin(ang))
    if abs(JIB_CLEW_DROP_M) > 1e-9:
        # vertical only: u (how far aft) is untouched, so the sail reshapes
        # rather than swinging forward
        v = max(float(v) - JIB_CLEW_DROP_M, 0.0)
    return u, float(v)


def jib_width_profile():
    """Jib planform: a plain triangle, no roach, built from the solved clew.

    Chord at height v runs from the luff aft to the leech. Below the clew the
    trailing edge is the foot, above it the leech, so the profile is a tent:
    zero at the tack, maximum at the clew height, zero at the head.
    """
    uc, vc = jib_clew()
    luff = JIB["luff"] / 1000.0
    fc = vc / luff                       # clew height as a luff fraction
    f = np.array([0.0, fc * 0.5, fc, fc + (1 - fc) * 0.5, 1.0])
    w = np.array([0.0, uc * 0.5, uc, uc * 0.5, 0.0])
    return f, w


def camber_profile(u, draft=0.11, draft_pos=0.40):
    """Out-of-plane belly as a fraction of chord, for chord fraction u.

    Sine arc peaking at draft_pos with maximum depth `draft` * chord. A 420
    main is sailed around 10-12% draft upwind with the deepest point about 40%
    aft; the exponent puts the peak there instead of at mid-chord.
    """
    u = np.clip(np.asarray(u, float), 0.0, 1.0)
    k = np.log(0.5) / np.log(max(draft_pos, 1e-6))
    return draft * np.sin(np.pi * np.power(u, k))


def build_sail(profile_fn, hoist, n_span=14, n_chord=9, draft=0.11,
               draft_pos=0.40, twist_flatten=0.45, side=1.0, curved=None):
    """Cambered sail surface in sail-plane coordinates.

    hoist          luff length in metres (set by the rig, not the sail rule)
    draft          maximum belly as a fraction of local chord at the foot
    twist_flatten  how much flatter the head is than the foot; sails are
                   twisted and flattened aloft, so a constant draft would put
                   too much belly in the head where the chord is tiny
    side           +1 or -1, which way the sail bellies (leeward)

    Returns (vertices (n,3) as (u aft, v up, w out), faces, meta).
    """
    f, w = profile_fn()
    vs = np.linspace(0.0, 1.0, n_span)
    if curved is None:
        curved = profile_fn is main_width_profile
    chords = _chord_at(f, w, vs, curved)
    V, F = [], []
    for i, (t, c) in enumerate(zip(vs, chords)):
        d = draft * (1.0 - twist_flatten * t)        # flatter aloft
        for j in range(n_chord):
            u = j / (n_chord - 1)
            bell = camber_profile(u, d, draft_pos) * c if c > 1e-9 else 0.0
            V.append((u * c, t * hoist, side * float(bell)))
    for i in range(n_span - 1):
        for j in range(n_chord - 1):
            a = i * n_chord + j
            b, cc, dd = a + 1, a + n_chord, a + n_chord + 1
            F += [(a, cc, b), (b, cc, dd)]
    V = np.array(V, float)
    return V, np.array(F, int), {"chords": chords, "heights": vs * hoist}


def _chord_at(f, w, t, curved=True):
    """Chord at height fractions t, with a CONVEX leech between stations.

    The rule gives widths at five heights; joining them with straight lines
    makes the leech a polygon and loses the roach curvature between stations,
    which is real sail area. A shape-preserving (monotone, no overshoot) cubic
    restores it without inventing a tuning factor -- PCHIP will not introduce
    bulges the measured points do not imply.
    """
    if not curved:
        # A jib has a straight leech and a straight foot: there is no roach to
        # recover, and curving between stations invented 3.7% of extra area.
        return np.interp(t, f, w)
    return PchipInterpolator(f, w, extrapolate=False)(np.clip(t, f[0], f[-1]))


def planform_area(profile_fn, hoist):
    """Flat (planform) area in m^2 -- what the class rule measures."""
    f, w = profile_fn()
    t = np.linspace(0, 1, 800)
    curved = profile_fn is main_width_profile
    return float(np.trapezoid(_chord_at(f, w, t, curved), t * hoist))


def surface_area(V, F):
    """True 3D area of the cambered surface: larger than the planform."""
    a = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return float(0.5 * np.linalg.norm(np.cross(a[1] - a[0], a[2] - a[0]), axis=1).sum())


def leech_arc(V, n_span, n_chord, above=None):
    """Arc length down the trailing edge of the built surface.

    `above` restricts to stations at or above that height fraction. The jib's
    widest point is its CLEW, not its foot, so the grid's trailing edge runs
    up the foot and then down the leech; measuring the whole edge returned
    4.855 m (foot 1.75 + leech 3.2) and looked like a geometry error when it
    was only the wrong span.
    """
    rows = range(n_span)
    if above is not None:
        rows = [i for i in rows if i / (n_span - 1) >= above - 1e-9]
    P = V[[i * n_chord + (n_chord - 1) for i in rows]]
    return float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())


def solve_main_hoist(target_leech=None, n_span=14, n_chord=9, lo=3.5, hi=7.0):
    if "hoist" in MAIN and target_leech is None:
        # A class that publishes its luff directly: use it rather than
        # back-solving one from the leech, which only agrees for a sail whose
        # roach profile is itself measured.
        return float(MAIN["hoist"]) / 1000.0
    """Hoist whose built leech arc matches the class leech length.

    The hoist is a RIG dimension, not a sail one, and the template's
    boom-to-masthead distance (4.695 m) produced a 5.257 m leech against the
    rule's 5.400 m. Rather than keep a geometry that contradicts the rule,
    solve for the hoist the rule implies and report the disagreement.
    """
    target = (target_leech if target_leech is not None else MAIN["leech"]) / 1000.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        V, F, _ = build_sail(main_width_profile, mid, n_span=n_span, n_chord=n_chord)
        if leech_arc(V, n_span, n_chord) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


if __name__ == "__main__":
    # Hoist comes from the rig, not the sail rule: boom to masthead.
    import json
    from pathlib import Path
    d = json.loads((Path(__file__).resolve().parent.parent /
                    "boat_template_fit.json").read_text())
    base, tip = np.array(d["base"], float), np.array(d["tip"], float)
    boom_z = float(d["dims"]["boom_z"])
    hoist_main = float(tip[2] - (base[2] + boom_z))
    print(f"mainsail hoist (boom to masthead): {hoist_main:.3f} m")
    h_rule = solve_main_hoist()
    print(f"mainsail hoist implied by the class leech: {h_rule:.3f} m "
          f"({h_rule - hoist_main:+.3f} m vs the template rig)")
    uc, vc = jib_clew()
    print(f"jib clew solved from the three sides: u {uc:.3f} m aft, v {vc:.3f} m up")
    for name, fn, hoist, want in (("mainsail", main_width_profile, h_rule, 7.40),
                                  ("jib", jib_width_profile, JIB["luff"] / 1000.0, 2.80)):
        V, F, meta = build_sail(fn, hoist, n_span=14, n_chord=9)
        pa = planform_area(fn, hoist)
        sa = surface_area(V, F)
        print(f"\n{name}:")
        print(f"  planform area {pa:.3f} m^2   (class ~{want:.2f})  "
              f"delta {100*(pa-want)/want:+.1f}%")
        print(f"  cambered surface area {sa:.3f} m^2  (+{100*(sa/pa-1):.1f}% over planform)")
        if name == "mainsail":
            print(f"  leech arc {leech_arc(V, 14, 9):.3f} m "
                  f"(class {MAIN['leech']/1000:.3f} m)")
        else:
            uc, vc = jib_clew()
            fc = vc / (JIB["luff"] / 1000.0)
            print(f"  leech arc above the clew {leech_arc(V, 14, 9, above=fc):.3f} m "
                  f"(class {JIB['leech']/1000:.3f} m)")
        print(f"  max chord {meta['chords'].max():.3f} m, verts {len(V)}, faces {len(F)}")
