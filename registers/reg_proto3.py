"""Register prototype v3 = v2 (reg_proto2.py, kept unchanged) + NESTED identity codes: the contrastive loss is applied to
the first 4, 8, 16, 32 and all 64 numbers of the code at once, so the earliest numbers carry the most identity and
one run shows how many dimensions identity needs. Boat pick is scored at each size.

v2 description:

  python reg_proto2.py SET_DIR OUT_PREFIX [STEPS]     train on split_v2 train; score + snapshot every 1000 steps

Changes from v1:
  1. Frame registers (log drone height, log focal, + "solve trusted" flag) are GIVEN inputs from the camera solve,
     like position; nothing predicts them. Withheld (learned vector) on 15% of training frames, so heading and speed
     can be scored with and without them, and a wrong height can be fed to see what it moves.
  3. Boat identity comes from a second pass in which the position token is hidden, so it cannot be read off where the
     boat sits in the frame.
  4. Scored and saved every 1000 steps (OUT_PREFIX_s01000.pt ...), so the best step is kept, not the last.
Unchanged: patch tokens + keypoint tokens (identity, xy, DINO feature at the point) + position token; pose register
(heading as von Mises with confidence, log speed as mean + log-variance) given or held out at random, predicted when
held out; modality dropout over keypoints / tokens; identity by InfoNCE between frames 2.4-12 s apart.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

from reg_proto import DEV, DT, G, NK, D, Data, gauss_nll, linear_baseline, vm_nll


class Proto2(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.tok_in = nn.Linear(DT, D); self.tok_pos = nn.Parameter(torch.randn(G * G, D) * 0.02); self.boat_flag = nn.Parameter(torch.zeros(2, D))
        self.kp_id = nn.Parameter(torch.randn(NK, D) * 0.02); self.kp_xy = nn.Sequential(nn.Linear(2, D), nn.GELU(), nn.Linear(D, D)); self.kp_feat = nn.Linear(DT, D)
        self.pos_in = nn.Sequential(nn.Linear(3, D), nn.GELU(), nn.Linear(D, D))
        self.frame_in = nn.Sequential(nn.Linear(3, D), nn.GELU(), nn.Linear(D, D)); self.frame_held = nn.Parameter(torch.zeros(D))
        self.query = nn.Parameter(torch.randn(2, D) * 0.02)                    # pose, boat
        self.give_pose = nn.Linear(3, D); self.pose_held = nn.Parameter(torch.zeros(D))
        layer = nn.TransformerEncoderLayer(D, 8, 4 * D, 0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, 3)
        self.pose_out = nn.Linear(D, 5)                                        # heading dir (2), log kappa, log speed mean, logvar
        self.boat_out = nn.Linear(D, 64)

    def forward(self, tok, kp, vis, boat, pos, fval, fgiven, pval, pgiven, use_kp, use_tok, use_pos):
        b = len(tok)
        t = self.tok_in(tok.float()) + self.tok_pos + self.boat_flag[boat.long()]
        samp = F.grid_sample(tok.float().transpose(1, 2).reshape(b, DT, G, G), (kp * 2 - 1).view(b, NK, 1, 2), align_corners=False)[..., 0].transpose(1, 2)
        k = self.kp_id + self.kp_xy(kp) + self.kp_feat(samp)
        q = self.query.expand(b, -1, -1).clone()
        q[:, 0] += pgiven[:, None] * self.give_pose(pval) + (1 - pgiven[:, None]) * self.pose_held
        fr = fgiven[:, None] * self.frame_in(fval) + (1 - fgiven[:, None]) * self.frame_held
        seq = torch.cat([q, self.pos_in(pos)[:, None], fr[:, None], k, t], 1)
        z = torch.zeros(b, 1, dtype=torch.bool, device=tok.device)
        pad = torch.cat([z, z, ~use_pos[:, None], z, ~(vis & use_kp[:, None]), (~use_tok[:, None]).expand(b, G * G)], 1)
        h = self.enc(seq, src_key_padding_mask=pad)
        return dict(pose=self.pose_out(h[:, 0]), boat=self.boat_out(h[:, 1]))     # raw code; each prefix is normalised on its own


def run(net: Proto2, d: Data, bt: dict, rng: np.random.Generator | None, mode: str = "both", frame: str = "given",
        frame_shift: float = 0.0, use_pos: bool = True) -> dict:
    b = len(bt["tok"]); dev = bt["tok"].device
    fval = torch.cat([bt["frame"], bt["frame_ok"].float()[:, None]], 1); fval[:, 0] += frame_shift
    pval = torch.cat([bt["head"], bt["lspeed"][:, None]], 1)
    if rng is not None:
        gs = torch.unique(bt["group"]); keep = torch.rand(len(gs), device=dev) >= 0.15
        fgiven = keep[torch.searchsorted(gs, bt["group"])].float()
        pgiven = (torch.rand(b, device=dev) < 0.5).float() * bt["head_ok"].float()
        u = torch.rand(b, device=dev); use_kp = ~((u < 0.25) | (u > 0.9)); use_tok = ~(((u >= 0.25) & (u < 0.5)) | (u > 0.9))
    else:
        fgiven = torch.full((b,), 1.0 if frame == "given" else 0.0, device=dev); pgiven = torch.zeros(b, device=dev)
        use_kp = torch.full((b,), mode in ("both", "kp"), dtype=torch.bool, device=dev); use_tok = torch.full((b,), mode in ("both", "tok"), dtype=torch.bool, device=dev)
    up = torch.full((b,), use_pos, dtype=torch.bool, device=dev)
    out = net(bt["tok"], bt["kp"], bt["vis"], bt["boat"], bt["pos"], fval, fgiven, pval, pgiven, use_kp, use_tok, up)
    return dict(out=out, pgiven=pgiven)


def pose_loss(o: dict, bt: dict) -> tuple[torch.Tensor, torch.Tensor]:
    out = {k: v.float() for k, v in o["out"].items()}; hp = 1 - o["pgiven"]
    w = lambda v, m: (v * m).sum() / m.sum().clamp_min(1)
    return w(vm_nll(out["pose"][:, :3], bt["head"]), hp * bt["head_ok"].float()), w(gauss_nll(out["pose"][:, 3:5], bt["lspeed"][:, None]), hp * bt["speed_ok"].float())


NEST = (4, 8, 16, 32, 64)


def id_loss(e: torch.Tensor, bt: dict, na: int) -> torch.Tensor:
    pos = bt["track"][:na, None] == bt["track"][None, na:]
    one = lambda l_, p_: (torch.logsumexp(l_, 1) - torch.logsumexp(l_.masked_fill(~p_, -1e4), 1))[p_.any(1)].mean()
    tot = 0.0
    for k in NEST:
        z = F.normalize(e.float()[:, :k], dim=-1); lg = (z[:na] @ z[na:].T) / 0.1
        tot = tot + 0.5 * (one(lg, pos) + one(lg.T, pos.T))
    return tot / len(NEST)


def batch(d: Data, rng: np.random.Generator, groups: list[int], pairs: int = 8) -> tuple[dict, int, list]:
    ps = [d.pair(rng, groups) for _ in range(pairs)]
    A = sum([p[0] for p in ps], []); B = sum([p[1] for p in ps], [])
    return d.batch(np.array(A + B)), len(A), ps


@torch.no_grad()
def score(net: Proto2, d: Data, tag: str) -> float:
    net.eval(); rng = np.random.default_rng(1); pairs = [d.pair(rng, d.test_groups) for _ in range(600)]
    head_both = None
    for mode, frame in (("both", "given"), ("kp", "given"), ("tok", "given"), ("geom", "given"), ("both", "withheld")):
        H, K, HY, HOK, SP, SSD, SY, SOK, chance = [], [], [], [], [], [], [], [], []; hit = {k: [] for k in NEST}
        for i in range(0, len(pairs), 8):
            chunk = pairs[i:i + 8]; A = sum([p[0] for p in chunk], []); B = sum([p[1] for p in chunk], []); na = len(A)
            bt = d.batch(np.array(A + B)); o = run(net, d, bt, None, mode, frame)["out"]
            H.append(F.normalize(o["pose"][:, :2], dim=1).cpu()); K.append(o["pose"][:, 2].cpu()); HY.append(bt["head"].cpu()); HOK.append(bt["head_ok"].cpu())
            SP.append(o["pose"][:, 3].cpu()); SSD.append(torch.exp(0.5 * o["pose"][:, 4].clamp(-6, 6)).cpu()); SY.append(bt["lspeed"].cpu()); SOK.append(bt["speed_ok"].cpu())
            if frame == "given":
                e = run(net, d, bt, None, mode, frame, use_pos=False)["out"]["boat"]; ta, tb = bt["track"][:na], bt["track"][na:]
                for k in NEST:
                    z = F.normalize(e.float()[:, :k], dim=-1); oa = ob = 0
                    for p in chunk:
                        la, lb = len(p[0]), len(p[1]); sim = z[oa:oa + la] @ z[na + ob:na + ob + lb].T; tA, tB = ta[oa:oa + la], tb[ob:ob + lb]
                        for q in range(la):
                            if (tB == tA[q]).any() and lb > 1:
                                hit[k].append(float(tB[sim[q].argmax()] == tA[q]))
                                if k == NEST[0]:
                                    chance.append(1 / lb)
                        oa += la; ob += lb
        H, K, HY, HOK, SP, SSD, SY, SOK = (torch.cat(v).numpy() for v in (H, K, HY, HOK, SP, SSD, SY, SOK))
        hd = np.degrees(np.arccos(np.clip((H[HOK] * HY[HOK]).sum(1), -1, 1))); kp_ = K[HOK]; conf = kp_ >= np.median(kp_)
        se = np.abs(SP[SOK] - SY[SOK]) * d.ss; st = np.abs(SY[SOK]) * d.ss
        lab = f"RESULT {tag} [{mode:4s}, frame {frame:8s}]"
        print(f"{lab} heading: median {np.median(hd):.1f} deg, within 45 deg {np.mean(hd < 45):.0%}, wrong way {np.mean(hd > 135):.0%}; most confident half {np.median(hd[conf]):.0f} vs least {np.median(hd[~conf]):.0f} deg (corr {spearmanr(-kp_, hd).correlation:+.2f})", flush=True)
        print(f"{lab} speed: median error {100 * (np.exp(np.median(se)) - 1):.0f}% (guess the average {100 * (np.exp(np.median(st)) - 1):.0f}%), confidence corr {spearmanr(SSD[SOK], se).correlation:+.2f}", flush=True)
        if hit[NEST[0]]:
            print(f"{lab} boat identity (position hidden), same boat 2.4-12 s later, using the first " + ", ".join(f"{k}: {np.mean(hit[k]):.0%}" for k in NEST) + f" numbers ({len(hit[NEST[0]])} tries, chance {np.mean(chance):.0%})", flush=True)
        if mode == "both" and frame == "given":
            head_both = float(np.median(hd))
    bt = d.batch(np.array(sum([p[0] for p in pairs[:60]], [])))
    base = run(net, d, bt, None, "both")["out"]["pose"]; hi = run(net, d, bt, None, "both", frame_shift=float(np.log(1.3) / d.fs[0]))["out"]["pose"]
    ds = float((hi[:, 3] - base[:, 3]).mean() * d.ss); dh = float(np.degrees(np.arccos(np.clip((F.normalize(hi[:, :2], dim=1) * F.normalize(base[:, :2], dim=1)).sum(1).cpu().numpy(), -1, 1))).mean())
    print(f"RESULT {tag} causal: a given height 30% too high changes predicted speed by {100 * (np.exp(ds) - 1):+.1f}% and heading by {dh:.1f} deg on average", flush=True)
    net.train(); return head_both


def main() -> None:
    sd, prefix = sys.argv[1:3]; steps = int(sys.argv[3]) if len(sys.argv) > 3 else 6000
    torch.manual_seed(0); rng = np.random.default_rng(0); d = Data(sd); linear_baseline(d)
    net = Proto2().to(DEV); opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=steps, pct_start=0.05); t0 = time.time(); best = (1e9, 0)
    for step in range(steps):
        bt, na, _ = batch(d, rng, d.train_groups)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = run(net, d, bt, rng); oi = run(net, d, bt, rng, use_pos=False)
        lh, ls = pose_loss(o, bt); lb = id_loss(oi["out"]["boat"], bt, na); loss = lh + ls + 0.5 * lb
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        if step % 500 == 0:
            print(f"RESULT step {step}: loss {float(loss):.3f}  heading {float(lh):.3f}  speed {float(ls):.3f}  boat {float(lb):.3f}  {time.time() - t0:.0f}s", flush=True)
        if (step + 1) % 1000 == 0:
            path = f"{prefix}_s{step + 1:05d}.pt"
            torch.save(dict(state=net.state_dict(), step=step + 1, norm=dict(fm=d.fm, fs=d.fs, sm=d.sm, ss=d.ss, pm=d.pm, ps=d.ps)), path)
            h = score(net, d, f"step {step + 1}"); best = min(best, (h, step + 1))
            print(f"RESULT saved {path}; best heading so far {best[0]:.1f} deg at step {best[1]}", flush=True)


if __name__ == "__main__":
    main()
