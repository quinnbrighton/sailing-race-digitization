"""One turn of the splat -> solve -> splat loop, gated on HELD-OUT agreement.

Splat agreement is the fit that matters -- the silhouette cannot separate an
exact fit from a decent one, which is why the texture exists. But agreement
measured against a splat the boat's own pose helped paint is agreement with
its own paint, and that number improves every cycle whether or not the fits
do. It has already misled this project twice: a renderer centring bias shrank
every boat ~3% with a healthy-looking residual, and a divergence-weighted
polish lowered its own residual while producing visibly worse outlines.

So the windows are halved. Half A paints texture A; every boat in half B is
re-solved and scored against texture A, and vice versa. No boat is ever
measured against paint it contributed, so the agreement number is honest and
can be used as the acceptance gate. The accepted poses from both halves then
paint the next full texture.

Frames half a second apart are near-duplicates, so the split is by WINDOW --
a boat-level split would leave each boat's own twin on the training side.
"""
from __future__ import annotations

import argparse
import glob
import pickle

import cv2
import numpy as np

import fit_mesh_to_mask as FM
import splat_mesh as SP
from refit_sweep import hue_invariant
from splat_colour_split import build, load_solves


def agreement(p, img_f, boat, TF, TL, tex, cov, sail=None):
    """Hue-invariant surface residual; lower is better agreement."""
    shp = boat.shape
    u, v, d, _ = FM.project_full(p)
    zb = SP.zbuffer(p, shp)
    tu = (u[TF] * TL).sum(1); tv = (v[TF] * TL).sum(1); tz = (d[TF] * TL).sum(1)
    xi = np.round(tu).astype(int); yi = np.round(tv).astype(int)
    ok = (xi >= 0) & (xi < shp[1]) & (yi >= 0) & (yi < shp[0])
    vis = np.zeros(len(TF), bool)
    vis[ok] = tz[ok] <= zb[yi[ok], xi[ok]] + 0.06
    vis &= ok & boat[np.clip(yi, 0, shp[0] - 1), np.clip(xi, 0, shp[1] - 1)]
    m = vis & cov
    if sail is not None:
        m = m & sail
    if m.sum() < 150:
        return float("nan"), 0
    col = SP.sample(img_f, tu, tv)
    return float(hue_invariant(col[m], tex[m]).mean()), int(m.sum())


def window_halves(wins, seed=11):
    wins = sorted(set(int(w) for w in wins))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(wins))
    return {wins[i]: ("A" if j < len(wins) / 2 else "B")
            for j, i in enumerate(order)}


def crop_of_key(c):
    shp = tuple(int(v) for v in c["shape"]); npx = int(np.prod(shp))
    boat = np.unpackbits(c["boat"])[:npx].reshape(shp).astype(bool)
    ign = np.unpackbits(c["ign"])[:npx].reshape(shp).astype(bool)
    img = cv2.imdecode(np.frombuffer(c["jpg"], np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    if img.shape[:2] != shp:
        img = cv2.resize(img, (shp[1], shp[0]))
    return boat & ~ign, img, shp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solves", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--cls", default="cfj")
    ap.add_argument("--min-hull", type=float, default=0.60)
    ap.add_argument("--min-scale", type=float, default=15.0)
    ap.add_argument("--keep", type=float, default=0.20,
                    help="fraction of boats to accept")
    ap.add_argument("--gate", default="disc", choices=("agree", "disc"),
                    help="agree: lowest held-out residual. disc: largest "
                         "residual RISE when the pose is perturbed")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scores-out", default="")
    a = ap.parse_args()

    FM.set_class(a.cls)
    TF, TL = SP.texels()
    gi = np.zeros(len(TF), np.int8)
    for k, key in enumerate(SP.GROUPS):
        lo, hi = FM.G[key]
        gi[(TF[:, 0] >= lo) & (TF[:, 0] < hi)] = k
    jib_t = gi == SP.GROUPS.index("jib")
    sailt = np.isin(gi, [SP.GROUPS.index("mainsail"), SP.GROUPS.index("jib")])
    pos = (FM.V0[TF] * TL[..., None]).sum(1)
    mj, mw = SP.mirror_resample(pos)

    corp = {(int(c["win"]), int(c["frame"]), int(c["obj"])): c
            for c in pickle.load(open(a.corpus, "rb"))}
    sol = load_solves(a.solves)
    picks = []
    for key, (p, r, extra) in sol.items():
        if key not in corp or p[4] < a.min_scale:
            continue
        if float(extra.get("hull", extra.get("hull_iou", 1.0))) < a.min_hull:
            continue
        picks.append(dict(win=key[0], frame=key[1], obj=key[2], p1=p,
                          goose=False, key=key))
    if a.limit:
        picks = picks[:a.limit]
    half = window_halves([p["win"] for p in picks])
    PA = [p for p in picks if half[p["win"]] == "A"]
    PB = [p for p in picks if half[p["win"]] == "B"]
    print(f"{len(picks)} boats -> half A {len(PA)}, half B {len(PB)} "
          f"({len(set(half.values()))} halves over "
          f"{len(set(half))} windows)", flush=True)

    texA, seenA = build(PA, corp, TF, TL, jib_t, sailt, mj, mw, gi)
    texB, seenB = build(PB, corp, TF, TL, jib_t, sailt, mj, mw, gi)
    covA, covB = seenA > 0, seenB > 0
    print(f"texture A {covA.sum()} texels, B {covB.sum()} texels", flush=True)

    rows = []
    for i, pk in enumerate(picks):
        c = corp[pk["key"]]
        got = crop_of_key(c)
        if got is None:
            continue
        boat, img, shp = got
        if boat.sum() < 400:
            continue
        imf = img.astype(np.float32)
        med = np.median(imf[boat], axis=0)
        imf = imf * (128.0 / np.maximum(med, 1.0))[None, None, :]
        # the OPPOSITE half's texture: paint this boat never touched
        tex, cov = (texB, covB) if half[pk["win"]] == "A" else (texA, covA)
        own, _ = agreement(pk["p1"], imf, boat, TF, TL,
                           *( (texA, covA) if half[pk["win"]] == "A"
                              else (texB, covB) ))
        held, n = agreement(pk["p1"], imf, boat, TF, TL, tex, cov)
        hs, _ = agreement(pk["p1"], imf, boat, TF, TL, tex, cov, sail=sailt)
        if not np.isfinite(held):
            continue
        # Per-boat discrimination: how much this boat's OWN residual rises
        # when its pose is moved somewhere known to be wrong. A boat that is
        # genuinely pinned pays a lot; a boat that merely looks like the fleet
        # average pays little however low its residual is. Agreement alone
        # selects for typicality, which is why gating on it produced a
        # texture with 43% less sail detail and NEGATIVE yaw discrimination.
        rise = []
        if a.gate == "disc":
            for dx, dyaw in ((1.0, 0.0), (0.0, 4.0), (0.0, -4.0)):
                q = np.asarray(pk["p1"], float).copy()
                q[5] += dx; q[0] += np.radians(dyaw)
                e, _ = agreement(q, imf, boat, TF, TL, tex, cov)
                if np.isfinite(e):
                    rise.append(e - held)
        disc = float(np.mean(rise)) if rise else float("nan")
        rows.append(dict(key=pk["key"], half=half[pk["win"]], own=own,
                         held=held, held_sail=hs, n=n, disc=disc,
                         scale=float(pk["p1"][4]),
                         yaw=float(np.degrees(pk["p1"][0]) % 360)))
        if (i + 1) % 200 == 0:
            print(f"  scored {i+1}/{len(picks)}", flush=True)

    H = np.array([r["held"] for r in rows])
    O = np.array([r["own"] for r in rows if np.isfinite(r["own"])])
    print(f"\n{len(rows)} boats scored")
    print(f"  agreement with OWN half   {np.median(O):7.3f}  "
          f"(flattering: includes this boat's own paint)")
    print(f"  agreement HELD OUT        {np.median(H):7.3f}  <- the gate")
    print(f"  the gap, {np.median(O) - np.median(H):+.3f}, is how much a boat "
          f"flatters itself; it is the\n  size of the error a same-half "
          f"measurement would hide each cycle.")

    if a.gate == "disc":
        D = np.array([r["disc"] for r in rows if np.isfinite(r.get("disc",
                                                                   np.nan))])
        cut = float(np.quantile(D, 1.0 - a.keep))
        keep = [r for r in rows
                if np.isfinite(r.get("disc", np.nan)) and r["disc"] >= cut]
        print(f"\naccepting {len(keep)}/{len(rows)} at per-boat "
              f"discrimination >= {cut:.3f}")
        ag = np.array([r["held"] for r in keep])
        print(f"  (their agreement is {np.median(ag):.2f} vs "
              f"{np.median(H):.2f} for all boats -- the gate does not simply "
              f"re-select the lowest-residual boats)")
    else:
        cut = float(np.quantile(H, a.keep))
        keep = [r for r in rows if r["held"] <= cut]
        print(f"\naccepting {len(keep)}/{len(rows)} at held-out agreement "
              f"<= {cut:.3f}")
    kk = {r["key"] for r in keep}
    acc = [p for p in picks if p["key"] in kk]
    tex, seen = build(acc, corp, TF, TL, jib_t, sailt, mj, mw, gi)
    cov = seen > 0
    pickle.dump(dict(TF=TF, TL=TL, tex=tex, seen=seen, gi=gi, n=len(acc),
                     keys=[p["key"] for p in acc],
                     gate=cut, keep=a.keep), open(a.out, "wb"))
    print(f"wrote {a.out}: {len(acc)} boats, {cov.sum()} texels, "
          f"median {np.median(seen[cov]):.0f} views")

    # coverage by heading -- the loop's real failure mode is narrowing onto
    # the headings it already covers, which every other number would miss
    yaw = np.array([r["yaw"] for r in rows])
    yk = np.array([r["yaw"] for r in keep])
    print("\nheading coverage (deg): kept / scored")
    for lo in range(0, 360, 45):
        tot = int(((yaw >= lo) & (yaw < lo + 45)).sum())
        got = int(((yk >= lo) & (yk < lo + 45)).sum())
        bar = "#" * int(30 * got / max(tot, 1))
        print(f"  {lo:3d}-{lo+45:3d}  {got:4d}/{tot:<4d} {bar}")
    if a.scores_out:
        pickle.dump(rows, open(a.scores_out, "wb"))
        print(f"\nwrote {a.scores_out}")


if __name__ == "__main__":
    main()
