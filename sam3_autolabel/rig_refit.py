"""Re-fit with every rig point whose finder is confident. Report on those boats.

The masthead alone was not enough -- pinning it let the fit rotate the spar and
cost 0.020 hull / 0.026 sail IoU. Each additional point removes a degree of
freedom the fit was using to cheat: masthead and gooseneck together fix the
mast line, the jib's head and tack fix the forestay.

Every prior is gated on its OWN finder's heatmap concentration, and the finders
are not equal -- held out, the masthead reaches 1.4 px, the jib's head and tack
3.45 and 3.48, the gooseneck only 11.95 px from 15 training labels on a point
that is often hidden behind the sails. So each gets a weight scaled by how well
it is actually found, and the gooseneck is gated hardest.

Reported paired against the same fit with no priors at all, on exactly the
boats where the targets were found, which is what makes it a fair comparison --
boats with no confident point are identical in both arms by construction.
"""
from __future__ import annotations

import argparse
import pickle

import cv2
import numpy as np
import torch

import fit_mesh_to_mask as FM
import keypoints as KP
import part_seg as PS
from masttip_human import TinyTip, peak, sample

# weight and gate per point, from each finder's own held-out error
# Weight set by each finder's own held-out error, gate by what its heatmap
# concentration has to clear. The gooseneck is 11.95 px and often hidden behind
# the sails, so it is weighted a third of the others and gated hardest -- on an
# earlier run it excluded itself from all 91 boats, which is the gate working.
# Gates lowered (user) so more boats carry the full set. The cost is real: the
# gooseneck's concentration is bimodal, jumping from 4 firings at 0.20 to 23 at
# 0.10, and the extra 19 are its low-confidence tail -- on training labels 13%
# of those miss by more than 10 px, and its HELD-OUT error is 11.95 px against
# the masthead's 1.4. Its weight stays small for that reason.
CFG = {"mast_top":  dict(ckpt="tip_deploy.pt",             w=0.30, gate=0.18),
       "main_clew": dict(ckpt="rignets/rig_main_clew.pt",  w=0.24, gate=0.18),
       "jib_head":  dict(ckpt="rignets/rig_jib_head.pt",   w=0.22, gate=0.18),
       "jib_tack":  dict(ckpt="rignets/rig_jib_tack.pt",   w=0.22, gate=0.18),
       "gooseneck": dict(ckpt="rignets/rig_gooseneck.pt",  w=0.08, gate=0.10)}


def find(net, img, centre, dev):
    P, _, (x0, y0) = sample(img, centre, np.random.default_rng(0), False)
    with torch.no_grad():
        x = torch.from_numpy(P).permute(2, 0, 1)[None].float().to(dev) / 255.
        hm = net(x)
        p = peak(hm)[0].cpu().numpy()
        g = torch.softmax(hm.flatten(1), 1)[0].reshape(hm.shape[1],
                                                       hm.shape[2]).cpu().numpy()
    yy, xx = np.unravel_index(int(np.argmax(g)), g.shape)
    Y, X = np.ogrid[:g.shape[0], :g.shape[1]]
    conc = float(g[((Y - yy) ** 2 + (X - xx) ** 2) <= 36].sum())
    return p + np.array([x0, y0], np.float32), conc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--poses", default="")
    ap.add_argument("--nets", required=True)
    ap.add_argument("--cls", default="cfj")
    ap.add_argument("--only", default="", help="comma list of points to use")
    ap.add_argument("--require", type=int, default=0,
                    help="only fit boats where at least this many points are "
                         "confident, so the result is not a mixture of boats "
                         "constrained to very different degrees")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    FM.set_class(a.cls)
    keys, names, _ = KP.candidates(FM.V0, FM.G, FM.AXR)
    rows = pickle.load(open(a.rows, "rb"))
    data = pickle.load(open(a.data, "rb"))
    corp = {}
    for c in pickle.load(open(a.corpus, "rb")):
        corp[(int(c["win"]), int(c["frame"]), int(c["obj"]))] = c
    poses = pickle.load(open(a.poses, "rb")) if a.poses else {}
    use = [p for p in (a.only.split(",") if a.only else CFG) if p in CFG]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    nets = {}
    for p in use:
        import os
        path = os.path.join(a.nets, CFG[p]["ckpt"]) if not CFG[p]["ckpt"].startswith("/") else CFG[p]["ckpt"]
        if not os.path.exists(path):
            print(f"  (no checkpoint for {p}, skipping)"); continue
        n = TinyTip().to(dev)
        n.load_state_dict(torch.load(path, map_location=dev,
                                     weights_only=False)["model"])
        n.eval(); nets[p] = n
    print(f"priors: " + ", ".join(f"{p} (w {CFG[p]['w']}, gate {CFG[p]['gate']})"
                                  for p in nets))

    todo = data if a.workers <= 1 else data[a.index::a.workers]
    out = []
    for d in todo:
        n = int(d["row"])
        r = rows[n]
        boat = r["b"]["boat"] & ~r["ig"]
        shp = boat.shape
        key = (int(r["b"].get("win", -1)), int(r["b"]["frame"]), int(r["b"]["obj"]))
        c = corp.get(key)
        if c is None or tuple(c["shape"]) != shp:
            continue
        seg = PS.segment_boat(boat, c["hull_u8"].astype(np.float32) / 255.,
                              c["sail_u8"].astype(np.float32) / 255., None)
        oh, os_, ig = (seg["label"] == 0), (seg["label"] == 1), seg["ignore"]
        if oh.sum() < 60 or os_.sum() < 60:
            continue
        p0 = np.asarray(poses[n]["p"] if n in poses else r["p"], float)
        u, v, _, _ = FM.project_full(p0)
        uvall = KP.positions(np.stack([u, v], 1), keys)
        pri, det = [], {}
        for pname, net in nets.items():
            ki = names.index(pname)
            uvp, conc = find(net, d["img"], uvall[ki], dev)
            det[pname] = (uvp, conc)
            if conc >= CFG[pname]["gate"]:
                pri.append((keys[ki], uvp, CFG[pname]["w"]))
        if not pri or len(pri) < a.require:
            continue
        pa, sa = FM.fit_seeded(boat, p0, obs_hull=oh, obs_sail=os_,
                               obs_any=boat, ignore=ig)
        pb, sb = FM.fit_seeded(boat, p0, obs_hull=oh, obs_sail=os_,
                               obs_any=boat, ignore=ig, kp_priors=pri)
        rec = dict(row=n, n_pri=len(pri),
                   pts=[p for p in nets if det[p][1] >= CFG[p]["gate"]],
                   # the poses and the measurements themselves, so the fits can
                   # be re-rendered and scored by point error -- the silhouette
                   # cannot separate an exact fit from a merely decent one,
                   # which is the whole reason the keypoints exist
                   p_base=np.asarray(pa, float).copy(),
                   p_pri=np.asarray(pb, float).copy(),
                   p_seed=p0.copy(),
                   det={k: (np.asarray(v[0], float), float(v[1]))
                        for k, v in det.items()})
        for tag, p in (("base", pa), ("pri", pb)):
            pr = FM.silhouette_parts(p, shp, exact=True, split=True)
            rec[f"hull_{tag}"] = float(FM.iou(pr["hull"], oh, ig))
            rec[f"sail_{tag}"] = float(FM.iou(pr["sail"], os_, ig))
            uu, vv, _, _ = FM.project_full(p)
            pts = KP.positions(np.stack([uu, vv], 1), keys)
            for pname in nets:
                if det[pname][1] >= CFG[pname]["gate"]:
                    rec[f"{pname}_{tag}"] = float(np.linalg.norm(
                        pts[names.index(pname)] - det[pname][0]))
        out.append(rec)

    if not out:
        print("no boats in this shard had a confident point")
        if a.out:
            pickle.dump(out, open(a.out, "wb"))
        return
    print(f"\n{len(out)} boats had at least one confident point")
    from collections import Counter
    cnt = Counter(tuple(sorted(o["pts"])) for o in out)
    for k, v in cnt.most_common(6):
        print(f"  {v:3d} boats with " + (", ".join(k) if k else "none"))
    hb = np.array([o["hull_base"] for o in out]); hp = np.array([o["hull_pri"] for o in out])
    sb = np.array([o["sail_base"] for o in out]); sp = np.array([o["sail_pri"] for o in out])
    from math import erfc, sqrt
    print(f"\n{'metric':12s} {'no priors':>10s} {'priors':>10s} {'better in':>11s} {'p':>9s}")
    for nm, b, q in (("hull IoU", hb, hp), ("sail IoU", sb, sp)):
        dd = q - b; m = int((dd != 0).sum()); k = int((dd > 0).sum())
        pv = erfc(abs((k - m / 2) / sqrt(max(m, 1) / 4)) / sqrt(2)) if m >= 8 else float("nan")
        print(f"{nm:12s} {b.mean():10.4f} {q.mean():10.4f} {k:5d}/{m:<5d} {pv:9.2g}")
    print("\ndistance from each prior's own measured point (px):")
    for pname in nets:
        kb = [o[f"{pname}_base"] for o in out if f"{pname}_base" in o]
        kp_ = [o[f"{pname}_pri"] for o in out if f"{pname}_pri" in o]
        if len(kb) >= 5:
            print(f"  {pname:11s} n={len(kb):3d}  {np.median(kb):6.2f} -> "
                  f"{np.median(kp_):6.2f}")
    if a.out:
        pickle.dump(out, open(a.out, "wb")); print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
