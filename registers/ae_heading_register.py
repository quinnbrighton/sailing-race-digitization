"""Heading labels from no-buoy solves, then a shape autoencoder fine-tuned with a heading register.
python ae_heading_register.py CLIP_DIR CROP_ROOT OUT.pt
1. Every clip is solved with no buoy data (camera corrected from the boats' heading guesses), then smoothed.
2. Self-consistency: the camera is solved again from each half of the boats alone; a clip is kept when the two
   halves give the boats the same direction of travel.
3. On kept clips the direction of travel (relative to the line of sight) is taken as the true heading.
4. The autoencoder gets two extra code numbers (the register) trained to be that heading; the other eight keep
   reconstructing the keypoint structure. Scored on clips held out of training.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from boat_iterative import fit as smooth_fit
from buoy_anchor import place, solve
from kp_heading_head import angle_err, describe, fit as fit_head
from kp_heading_joint import build
from kp_topdown import KP_DIR
from kp_topdown_embed import AE, LAT
from nobuoy_final import final

SHOT_CHANGE = {"otr2026_51800", "otr2026_55900", "otr2026_79650"}
DEV = "cuda"


class AEH(nn.Module):
    """The shape autoencoder with a 2-number heading register added to its code."""

    def __init__(self, old: AE) -> None:
        super().__init__()
        self.nk = old.nk
        self.enc = nn.Sequential(nn.Linear(3 * self.nk, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, LAT + 2))
        self.dec = nn.Sequential(nn.Linear(LAT + 2, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 2 * self.nk))
        with torch.no_grad():
            for i in (0, 2):
                self.enc[i].load_state_dict(old.enc[i].state_dict()); self.dec[i + 2].load_state_dict(old.dec[i + 2].state_dict())
            self.enc[4].weight[:LAT] = old.enc[4].weight; self.enc[4].bias[:LAT] = old.enc[4].bias
            self.enc[4].weight[LAT:] *= 0.1; self.enc[4].bias[LAT:] = 0
            self.dec[0].weight[:, :LAT] = old.dec[0].weight; self.dec[0].weight[:, LAT:] = 0; self.dec[0].bias.copy_(old.dec[0].bias)

    def forward(self, x: torch.Tensor, seen: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        code = self.enc(torch.cat([x.flatten(1), seen], 1))
        return self.dec(code).view(-1, self.nk, 2), code


def train(old: AE, kp: torch.Tensor, seen: torch.Tensor, full: torch.Tensor, y: torch.Tensor, has: torch.Tensor, steps: int = 5000, seed: int = 0) -> AEH:
    torch.manual_seed(seed)
    net = AEH(old).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), 5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    n = len(kp)
    for _ in range(steps):
        i = torch.randint(0, n, (512,), device=DEV)
        tgt, sn, yy, hh = full[i], seen[i], y[i].clone(), has[i]
        b = len(i)
        c = tgt.mean(1, keepdim=True)
        th = (torch.rand(b, device=DEV) * 2 - 1) * 0.08; sc = 0.85 + 0.3 * torch.rand(b, device=DEV); mir = (torch.rand(b, device=DEV) < 0.5).float() * 2 - 1
        rot = torch.stack([torch.stack([torch.cos(th) * mir, -torch.sin(th)], -1), torch.stack([torch.sin(th) * mir, torch.cos(th)], -1)], 1)
        tgt = ((tgt - c) @ rot.transpose(1, 2)) * sc[:, None, None] + c + (torch.rand(b, 1, 2, device=DEV) - 0.5) * 0.08
        yy[:, 0] = yy[:, 0] * mir  # a mirrored boat travels the other way across the view
        x = tgt + 0.004 * torch.randn_like(tgt)
        rate = torch.rand(b, 1, device=DEV) * 0.3; u = torch.rand(b, net.nk, device=DEV)
        jump = (u >= rate / 2) & (u < rate)
        x = torch.where(jump[..., None], torch.rand_like(x), x)
        sn = sn * (u >= rate / 2).float()
        rec, code = net(x * sn[..., None], sn)
        reg = code[:, LAT:]
        loss_r = F.smooth_l1_loss(rec, tgt, beta=0.02)
        cos = F.cosine_similarity(reg, yy, dim=1)
        loss_h = (((1 - cos) + 0.1 * (reg.norm(dim=1) - 1) ** 2) * hh).sum() / hh.sum().clamp(min=1)
        loss = loss_r + 0.02 * loss_h
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return net.eval()


def main() -> None:
    clip_dir, root, out = sys.argv[1:4]
    data, clips = build(clip_dir, root)
    kf = np.array(json.load(open("../harvest_run/kp128/boat_kalman_both.json"))["conf"][3:])
    med = torch.load(f"{KP_DIR}/kp.pt", weights_only=False)["med"]
    old = AE(len(med)); old.load_state_dict(torch.load(f"{KP_DIR}/ae.pt", map_location="cpu")); old.eval()

    rows = {k: [] for k in ("kp", "seen", "y", "has", "clip", "ok")}
    print(f"RESULT {len(clips)} clips solved with no buoy data. Self-consistency: camera solved from each half of the boats alone; direction of travel compared")
    kept = []
    for c in clips:
        boats, ns, cam = data[c]
        z, tr = np.load(f"{clip_dir}/{c}.npz"), np.load(f"{clip_dir}/{c}_map_tracks.npz")
        sol = solve(boats, [], cam["pos"], 500.0, 1e4, True)
        cam_pos = cam["pos"] + sol["shift"]
        note, ang_med, sp_med = "", np.nan, np.nan
        if len(boats) >= 4:
            sa, sb = (solve(boats[h::2], [], cam["pos"], 500.0, 1e4, True) for h in (0, 1))
            ang, dsp = [], []
            for b in boats:
                one = np.ones(len(b["k"]))
                va, vb = (np.gradient(smooth_fit({"t": b["t"], "obs": place(b["raw"], b["k"], cam["pos"], s), "cam": cam["pos"][b["k"]]}, one > 0, one, one, 2.0), b["t"], axis=0) * 6 for s in (sa, sb))
                na, nb = np.hypot(*va.T), np.hypot(*vb.T)
                mv = (na > 0.5) & (nb > 0.5)
                ang.append(np.degrees(np.arccos(np.clip((va * vb).sum(1)[mv] / (na * nb)[mv], -1, 1)))); dsp.append(np.abs(na - nb))
            ang_med, sp_med = float(np.median(np.concatenate(ang))), float(np.median(np.concatenate(dsp)))
        ok = len(boats) >= 4 and c not in SHOT_CHANGE and ang_med < 15 and sp_med < 0.5
        note = "shot change" if c in SHOT_CHANGE else "fewer than 4 boats" if len(boats) < 4 else ""
        n_lab = 0
        for i, b in enumerate(boats):
            m = tr["boat"] == i + 1
            det, k = tr["det"][m], b["k"]
            conf = np.stack([1 - (z["agree"][det] > 0.5).mean(1), (~tr["good"][m]).astype(float), z["pres"][det]], 1)
            p = final(b["t"], place(b["raw"], k, cam["pos"], sol), cam["pos"][k], np.exp(-conf @ kf), b["hd"])
            v = np.gradient(p, b["t"], axis=0) * 6
            sp = np.hypot(*v.T)
            los = p - cam_pos[k]; los = los / np.hypot(*los.T)[:, None]
            y = np.stack([v[:, 0] * los[:, 1] - v[:, 1] * los[:, 0], (v * los).sum(1)], 1) / np.maximum(sp, 1e-6)[:, None]
            box = z["box"][det]
            centre = np.stack([0.5 * (box[:, 0] + box[:, 2]), 0.5 * (box[:, 1] + box[:, 3])], 1)
            side = 1.25 * np.maximum(box[:, 2] - box[:, 0], box[:, 3] - box[:, 1])
            seen = (z["agree"][det] > 0.5)
            use = seen.sum(1) >= 20
            has = use & tr["good"][m] & (sp > 0.5)
            rows["kp"].append(((z["kp"][det] - centre[:, None]) / side[:, None, None] + 0.5)[use]); rows["seen"].append(seen[use]); rows["y"].append(y[use]); rows["has"].append(has[use])
            rows["clip"].append(np.full(use.sum(), c)); rows["ok"].append(np.full(use.sum(), ok))
            n_lab += int(has.sum())
        v_, s0 = c.split("_")
        sec = int(s0) / 29.97
        print(f"RESULT   {v_} {int(sec // 60):>2}:{int(sec % 60):02d}  boats {len(boats)}  halves disagree by {ang_med:5.1f} deg, {sp_med:4.2f} m/s  {'KEPT' if ok else 'dropped'} {note}  ({n_lab} labelled frames)", flush=True)
        kept += [c] if ok else []
    d = {k: np.concatenate(v) for k, v in rows.items()}
    print(f"RESULT kept {len(kept)} of {len(clips)} clips; {int((d['has'] & d['ok']).sum())} frames with a heading label")

    kp = torch.tensor(d["kp"], dtype=torch.float32, device=DEV); seen = torch.tensor(d["seen"], dtype=torch.float32, device=DEV)
    old = old.to(DEV)
    with torch.no_grad():
        code_old = old.encode(kp * seen[..., None], seen)
        full = torch.where(seen[..., None] > 0, kp, old.decode(code_old))  # points that did not agree with the image are filled in by the original autoencoder
    y = torch.tensor(d["y"], dtype=torch.float32, device=DEV); has = torch.tensor(d["has"] & d["ok"], dtype=torch.float32, device=DEV)
    code_np = code_old.cpu().numpy()
    mu, sd = code_np.mean(0), code_np.std(0)
    xs = ((code_np - mu) / sd).astype(np.float32)
    height = (kp[:, :, 1].amax(1) - kp[:, :, 1].amin(1)).clamp(min=0.05)

    def recon_err(rec: torch.Tensor, m: np.ndarray) -> float:
        mt = torch.tensor(m, device=DEV)
        return float((((rec - kp).norm(dim=-1) * seen).sum(1) / seen.sum(1) / height)[mt].median())

    fold = {c: i % 5 for i, c in enumerate(kept)}
    pred = {k: np.full((len(xs), 2), np.nan, np.float32) for k in ("linear probe on the frozen code", "small network on the frozen code", "heading register (fine-tuned autoencoder)")}
    rec_new, rec_old = [], []
    lab = d["has"] & d["ok"]
    for f in range(5):
        te = np.isin(d["clip"], [c for c in kept if fold[c] == f]); trn = d["ok"] & ~te
        for name, hidden in (("linear probe on the frozen code", 0), ("small network on the frozen code", 32)):
            head = fit_head(xs[trn & lab], d["y"][trn & lab].astype(np.float32), hidden)
            with torch.no_grad():
                pred[name][te] = head(torch.tensor(xs[te], device=DEV)).cpu().numpy()
        ti = torch.tensor(np.where(trn)[0], device=DEV)
        net = train(old, kp[ti], seen[ti], full[ti], y[ti], has[ti])
        with torch.no_grad():
            rec, code = net(kp * seen[..., None], seen)
            pred["heading register (fine-tuned autoencoder)"][te] = code[te][:, LAT:].cpu().numpy()
            rec_new.append(recon_err(rec, te)); rec_old.append(recon_err(old.decode(code_old), te))
        print(f"RESULT fold {f + 1}/5 done ({int(te.sum())} held-out frames from {sum(fold[c] == f for c in kept)} clips)", flush=True)
    te_all = lab & np.isfinite(pred["linear probe on the frozen code"][:, 0])
    print("RESULT heading on clips held out of training (truth = direction of travel on the no-buoy solve):")
    for name, p in pred.items():
        print("RESULT ", end=""); describe(name, p[te_all], d["y"][te_all])
    reg = pred["heading register (fine-tuned autoencoder)"]
    for c in kept:
        m = te_all & (d["clip"] == c)
        print(f"RESULT    {c}: register {np.median(angle_err(reg[m], d['y'][m])):.0f} deg, linear probe {np.median(angle_err(pred['linear probe on the frozen code'][m], d['y'][m])):.0f} deg  ({int(m.sum())} frames)")
    print(f"RESULT keypoint structure given back on held-out clips (median miss at seen points, in boat heights): original autoencoder {np.mean(rec_old):.4f}, with register {np.mean(rec_new):.4f}")

    ti = torch.tensor(np.where(d["ok"])[0], device=DEV)
    net = train(old, kp[ti], seen[ti], full[ti], y[ti], has[ti])
    with torch.no_grad():
        code = net(kp * seen[..., None], seen)[1].cpu().numpy()
    shape, regc = code[:, :LAT], code[:, LAT:]
    r2 = [1 - np.linalg.lstsq(np.c_[shape[lab], np.ones(lab.sum())], d["y"][lab][:, j], rcond=None)[1][0] / np.sum((d["y"][lab][:, j] - d["y"][lab][:, j].mean()) ** 2) for j in range(2)]
    r2o = [1 - np.linalg.lstsq(np.c_[code_np[lab], np.ones(lab.sum())], d["y"][lab][:, j], rcond=None)[1][0] / np.sum((d["y"][lab][:, j] - d["y"][lab][:, j].mean()) ** 2) for j in range(2)]
    print(f"RESULT heading still readable from the other eight numbers (variance explained, sideways / away): {r2[0]:.0%} / {r2[1]:.0%}; from the original eight: {r2o[0]:.0%} / {r2o[1]:.0%}; register length median {np.median(np.hypot(*regc.T)):.2f}")
    torch.save({"state": net.cpu().state_dict(), "lat": LAT, "register": "code[:, 8:10] = (sideways to the right, away) share of travel relative to the line of sight", "clips": kept}, out)
    print("RESULT wrote", out)


if __name__ == "__main__":
    main()
