"""Look straight down the luff: which way does each mesh's sail bow?

The two meshes differ only in the sign of a displacement off the flat sail
panel, so the only honest way to see them is in section -- from the masthead,
down the luff axis, where the chord becomes a curve and its bow is simply to
one side or the other of the straight line from luff to clew.
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import fit_mesh_to_mask as FM


def boat_frame_V(p, cs):
    """The articulated mesh in the BOAT frame, with camber sign forced.

    Mirrors project_full's construction up to the point where the pose is
    applied -- the pose is exactly what has to be left out to see the shape.
    """
    tm = float(p[7]); a = float(np.clip(p[9], 0.0, 1.0))
    flat0, d0 = FM._SAILV[0.0]
    flat1, d1 = FM._SAILV[1.0]
    tj = FM._tie_jib(tm)
    fl = (1 - a) * flat0 + a * flat1
    dl = (1 - a) * d0 + a * d1
    fl, dl = FM._jib_ease(fl, dl, tj)
    fl, dl = FM._main_ease(fl, dl, tm)
    dl = FM._jib_belly_side(dl)
    V = FM.articulate(fl + cs * dl, FM.G, FM.AXR,
                      float(np.clip(tm, -FM.MAIN_MAX, FM.MAIN_MAX)), tj)
    return V


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tm", type=float, default=0.5,
                    help="mainsheet angle: which side the clew is on")
    ap.add_argument("--span", type=float, default=0.45,
                    help="height up the luff to section, 0 foot .. 1 head")
    ap.add_argument("--cls", default="cfj")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    FM.set_class(a.cls)
    p = np.array([0.0, 0.0, 0.0, 0.0, 26.0, 0.0, 0.0, a.tm, 0.0, 0.5])

    a0, b0 = FM.AXR["mainsail"]
    L = np.asarray(b0, float) - np.asarray(a0, float)
    L /= np.linalg.norm(L)                       # up the luff
    # the plane we look at, seen from the masthead down
    e1 = np.array([1.0, 0.0, 0.0]); e1 -= (e1 @ L) * L; e1 /= np.linalg.norm(e1)
    e2 = np.cross(L, e1)

    V0 = boat_frame_V(p, +1.0)
    hl, hh = FM.G["hull"]; jl, jh = FM.G["jib"]
    H = V0[hl:hh] - a0
    hx, hy = H @ e1, H @ e2
    # bow: the jib tack sits at the stem, so it says which way is forward
    J = V0[jl:jh] - a0
    jx = J @ e1
    fwd = 1.0 if jx.mean() > 0 else -1.0

    ml, mh = FM.G["mainsail"]
    NSPAN, NCHORD = 14, 9
    assert mh - ml == NSPAN * NCHORD, (mh - ml)
    fig, ax = plt.subplots(figsize=(7.2, 7.2))
    ax.plot(hx * fwd, hy, ".", ms=1.4, color="#9aa4b2", label="hull (plan)")
    cols = {+1.0: "#e8513f", -1.0: "#2f7de1"}
    bows = {}
    for cs in (+1.0, -1.0):
        V = boat_frame_V(p, cs)
        M = V[ml:mh] - a0
        # ONE span station, taken by INDEX. The mainsail is a 14 x 9 grid,
        # and selecting by height instead picks a band holding two or three
        # chords of different lengths; joining those drew a zigzag that
        # looked like the two meshes ending in different places. Taking a
        # grid row also guarantees both meshes get the SAME cloth, which is
        # what makes the mirror visible rather than a sampling difference.
        row = int(round(a.span * (NSPAN - 1)))
        idx = np.arange(row * NCHORD, row * NCHORD + NCHORD)
        mx, my = (M @ e1)[idx] * fwd, (M @ e2)[idx]
        ax.plot(mx, my, "-o", lw=2.6, ms=3.4, color=cols[cs],
                label=f"mainsail chord, camber {cs:+.0f}")
        # the bow: how far the cloth sits off the straight luff-to-clew line
        chord = np.interp(mx, [mx[-1], mx[0]], [my[-1], my[0]])
        bows[cs] = float(np.mean(my - chord))
    ax.plot(0, 0, "k+", ms=14, mew=2.2, label="luff / mast")
    ax.axhline(0, color="#d0d4da", lw=0.8, zorder=0)
    ax.annotate("BOW", (max(hx * fwd) * 0.92, 0), ha="center", va="bottom",
                fontsize=11, color="#4a5260")
    ax.annotate("port  (+)", (0, max(abs(hy)) * 1.02), ha="center",
                fontsize=10, color="#4a5260")
    ax.annotate("starboard  (-)", (0, -max(abs(hy)) * 1.02), ha="center",
                va="top", fontsize=10, color="#4a5260")
    ax.set_aspect("equal")
    ax.set_xlabel("fore-aft  (m)"); ax.set_ylabel("athwartships  (m)")
    side = lambda b: "PORT" if b > 0 else "STARBOARD"
    ax.set_title(f"looking down the luff from the masthead   (tm = {a.tm:+.2f},"
                 f" clew to {'port' if a.tm > 0 else 'starboard'})\n"
                 f"camber +1 bows {side(bows[1.0])} "
                 f"({bows[1.0]:+.3f} m)      "
                 f"camber -1 bows {side(bows[-1.0])} "
                 f"({bows[-1.0]:+.3f} m)", fontsize=11)
    ax.legend(loc="lower left", fontsize=9, framealpha=0.95)
    fig.tight_layout(); fig.savefig(a.out, dpi=135)
    print(f"camber +1: mean bow {bows[1.0]:+.4f} m -> {side(bows[1.0])}")
    print(f"camber -1: mean bow {bows[-1.0]:+.4f} m -> {side(bows[-1.0])}")
    print(f"the two are mirrors: sum {bows[1.0] + bows[-1.0]:+.5f} m "
          f"(0 = exact)")
    sheet = +1.0 if a.tm > 0 else -1.0
    print(f"the sheeting-side rule would pick camber {sheet:+.0f}, i.e. bow "
          f"to {side(bows[sheet])}, the same side as the clew")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
