"""Register prototype v8 = v7 (reg_proto7.py) without per-boat codes.

  python reg_proto8.py SET_DIR OUT_PREFIX [STEPS]      default 12000 steps; score + snapshot every 2000

All boats are the same class, so a per-boat appearance code makes no sense (in v6 rebuilding from the boat's own code
instead of the swapped one gained only 0.3 points, and 2 numbers per cell did as well as 16). So:
  - ONE code per crop, from the crop itself: a 4 x 4 grid, up to 4 numbers per cell (nested 1 / 2 / 4). No swapping.
  - similar across frames: the same boat's code 2.4-12 s apart must be close RELATIVE to the distance between codes of
    different boats (a ratio, so shrinking the code cannot fake it).
  - pose stays out of it: an adversary predicts heading and speed from the whole code, the encoder defeats it
    (gradient reversal). Heading changes between frames, so the similarity pull pushes pose out too.
  - no frame register; position + pixel size given; registers: heading (von Mises) + log speed (Gaussian), held out or given.
"""
from __future__ import annotations

import copy
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import reg_proto6 as v6
from reg_proto import DEV, G, gauss_nll, vm_nll
from reg_proto5 import PairSampler
from reg_proto6 import Data6, contrast_tokens
from reg_proto7 import Proto7, Reverse

D, GC = v6.D, v6.GC
CC = 4                                       # numbers per grid cell
NEST = (1, 2, 4)


class Proto8(Proto7):
    def __init__(self, mean_tok: torch.Tensor | None = None) -> None:
        super().__init__(mean_tok)
        del self.moment_out, self.m_in
        self.latent_out, self.z_in = nn.Linear(D, CC), nn.Linear(CC, D)
        self.mem_type = nn.Parameter(torch.randn(4, D) * 0.02)
        self.adv = nn.Sequential(nn.Linear(GC * GC * CC, D), nn.GELU(), nn.Linear(D, D), nn.GELU(), nn.Linear(D, 3))

    def decode(self, z, head, lspeed, ps, sc):
        extra = torch.stack([self.head_in(head), self.speed_in(lspeed[:, None]), ps, sc], 1) + self.mem_type
        o = self.dec(self.dec_q.expand(len(z), -1, -1), torch.cat([self.z_in(z) + self.z_pos, extra], 1))
        return self.tok_base + self.tok_out(o[:, :G * G]), self.kp_out(o[:, G * G:])


def _encode(net: Proto8, bt: dict, pval, pgiven, use_kp, use_tok) -> dict:
    """Proto7.encode, minus the moment output (its query slot is left in place, unused by the decoder)."""
    tok, kp = bt["tok"], bt["kp"]; b = len(tok)
    t = net.tok_in(tok.float()) + net.tok_pos + net.boat_flag[bt["boat"].long()]
    samp = F.grid_sample(tok.float().transpose(1, 2).reshape(b, v6.DT, G, G), (kp * 2 - 1).view(b, v6.NK, 1, 2), align_corners=False)[..., 0].transpose(1, 2)
    k = net.kp_id + net.kp_xy(kp) + net.kp_feat(samp)
    q = net.query.expand(b, -1, -1).clone()
    q[:, 0] += pgiven[:, None] * net.give_pose(pval) + (1 - pgiven[:, None]) * net.pose_held
    ps, sc = net.pos_in(bt["pos"]), net.scale_in(bt["scale"])
    seq = torch.cat([q, ps[:, None], sc[:, None], k, t], 1); nq = q.shape[1]
    z0 = torch.zeros(b, nq + 2, dtype=torch.bool, device=tok.device)
    h = net.enc(seq, src_key_padding_mask=torch.cat([z0, ~(bt["vis"] & use_kp[:, None]), (~use_tok[:, None]).expand(b, G * G)], 1))
    return dict(pose=net.pose_out(h[:, 0]), code=net.latent_out(h[:, 3:3 + GC * GC]), ps=ps, sc=sc)


def forward(net: Proto8, bt: dict, train: bool, mode: str = "both", kc: int = CC, head_override: torch.Tensor | None = None) -> dict:
    b = len(bt["tok"]); dev = bt["tok"].device
    pval = torch.cat([bt["head"], bt["lspeed"][:, None]], 1)
    if train:
        pgiven = (torch.rand(b, device=dev) < 0.5).float() * bt["head_ok"].float()
        u = torch.rand(b, device=dev); use_kp = ~((u < 0.25) | (u > 0.9)); use_tok = ~(((u >= 0.25) & (u < 0.5)) | (u > 0.9))
        kcs = torch.tensor(NEST, device=dev)[torch.randint(len(NEST), (b,), device=dev)]
    else:
        pgiven = torch.zeros(b, device=dev)
        use_kp = torch.full((b,), mode in ("both", "kp"), dtype=torch.bool, device=dev); use_tok = torch.full((b,), mode in ("both", "tok"), dtype=torch.bool, device=dev)
        kcs = torch.full((b,), kc, device=dev)
    e = _encode(net, bt, pval, pgiven, use_kp, use_tok)
    code_full = e["code"].float()
    z = e["code"] * (torch.arange(CC, device=dev)[None, None] < kcs[:, None, None]).float()
    pose = e["pose"].float(); hp, sp = F.normalize(pose[:, :2], dim=1), pose[:, 3]
    use_h = (pgiven * bt["head_ok"].float())[:, None]; use_s = pgiven * bt["speed_ok"].float()
    head = use_h * bt["head"] + (1 - use_h) * hp if head_override is None else head_override
    tok_hat, kp_hat = net.decode(z, head, use_s * bt["lspeed"] + (1 - use_s) * sp, e["ps"], e["sc"])
    return dict(pose=pose, tok=tok_hat.float(), kp=kp_hat.float(), pgiven=pgiven, code=code_full,
                adv=net.adv(Reverse.apply(z.flatten(1))).float())


def similarity_ratio(code: torch.Tensor, zf: torch.Tensor, rm: torch.Tensor, group: torch.Tensor) -> torch.Tensor:
    """Mean squared distance to the same boat's code in the other frame / to codes of other boats (other frames)."""
    c = code.flatten(1); same = ((c - c[zf]) ** 2).sum(1)
    j = torch.randperm(len(c), device=c.device); other = ((c - c[j]) ** 2).sum(1); ok_o = (group != group[j]).float()
    return (same * rm).sum() / rm.sum().clamp_min(1) / ((other * ok_o).sum() / ok_o.sum().clamp_min(1)).clamp_min(1e-6)


def losses(o: dict, bt: dict, zf: torch.Tensor, rm: torch.Tensor, base: torch.Tensor) -> tuple[torch.Tensor, dict]:
    w = lambda v, mk: (v * mk).sum() / mk.sum().clamp_min(1)
    one = torch.ones_like(rm)
    cos = F.cosine_similarity(o["tok"], bt["tok"].float(), dim=-1); wt = 0.1 + 0.9 * bt["boat"].float()
    l_tok = ((1 - cos) * wt).sum() / wt.sum()
    l_con = contrast_tokens(o["tok"], bt["tok"], base, bt["boat"], one.bool())
    m_ = bt["boat"]; real_c = bt["tok"].float() - base
    l_mse = ((o["tok"] - base - real_c)[m_] ** 2).sum(-1).mean() / (real_c[m_] ** 2).sum(-1).mean().clamp_min(1e-6)
    l_kp = 10 * w((o["kp"][..., :2] - bt["kp"]).abs().sum(-1), bt["vis"].float()) + 0.1 * F.binary_cross_entropy_with_logits(o["kp"][..., 2], bt["vis"].float())
    hp = 1 - o["pgiven"]
    l_h = w(vm_nll(o["pose"][:, :3], bt["head"]), hp * bt["head_ok"].float()); l_s = w(gauss_nll(o["pose"][:, 3:5], bt["lspeed"][:, None]), hp * bt["speed_ok"].float())
    a = o["adv"]; l_adv = w(1 - F.cosine_similarity(a[:, :2], bt["head"], dim=1), bt["head_ok"].float()) + w((a[:, 2] - bt["lspeed"]) ** 2, bt["speed_ok"].float())
    l_sim = similarity_ratio(o["code"], zf, rm, bt["group"])
    return (l_tok + 0.5 * l_con + l_mse + l_kp + l_h + l_s + l_adv + 0.5 * l_sim,
            dict(tokens=float(l_tok), contrast=float(l_con), size=float(l_mse), keypoints=float(l_kp), heading=float(l_h), speed=float(l_s),
                 adversary=float(l_adv), similarity=float(l_sim)))


@torch.no_grad()
def probe_heading(codes: np.ndarray, head: np.ndarray) -> float:
    """Fresh ridge fit code -> heading on half the crops, median error on the other half (deg)."""
    n = len(codes) // 2; A = np.c_[codes, np.ones(len(codes))]
    wv = np.linalg.solve(A[:n].T @ A[:n] + 1.0 * np.eye(A.shape[1]), A[:n].T @ head[:n])
    p = A[n:] @ wv; p /= np.linalg.norm(p, axis=1, keepdims=True) + 1e-9
    return float(np.median(np.degrees(np.arccos(np.clip((p * head[n:]).sum(1), -1, 1)))))


@torch.no_grad()
def score(net: Proto8, d: Data6, tag: str, probe_init: float) -> None:
    net.eval(); rng = np.random.default_rng(1); pb = [PairSampler(d, d.test_groups)(rng) for _ in range(10)]
    cs = lambda a, b_: F.cosine_similarity(a, b_.float(), dim=-1); base = net.tok_base
    for mode, kc in [("both", c) for c in NEST] + [("tok", CC), ("kp", CC), ("geom", CC)]:
        C_, vn, vd, DR, DB, NR, NB, KE = [], 0.0, 0.0, [], [], [], [], []
        for bt, _, _ in pb:
            o = forward(net, bt, False, mode, kc); m = bt["boat"]
            real, reb = bt["tok"].float() - base, o["tok"] - base
            C_.append(cs(reb, real)[m]); r_, p_ = real[m], reb[m]; vn += float(((r_ - p_) ** 2).sum()); vd += float(((r_ - r_.mean(0)) ** 2).sum())
            j = torch.randperm(len(real), device=DEV); both = m & m[j]; DR.append(cs(real, real[j])[both]); DB.append(cs(reb, reb[j])[both])
            NR.append(real[m].norm(dim=-1)); NB.append(reb[m].norm(dim=-1)); KE.append(((o["kp"][..., :2] - bt["kp"]).norm(dim=-1) * 224)[bt["vis"]])
        print(f"RESULT {tag} [{mode:4s}, code {kc}/cell = {kc * GC * GC} numbers] tokens: boat-specific cosine {torch.cat(C_).mean():.3f}, "
              f"real variation reproduced {1 - vn / vd:.1%}, size {torch.cat(NB).mean() / torch.cat(NR).mean():.2f} of real, two different boats look alike "
              f"{torch.cat(DB).mean():.3f} (real {torch.cat(DR).mean():.3f}); keypoints {torch.cat(KE).median():.1f} px", flush=True)
    H, HY, HOK, SP, SY, SOK, CODE, SIM = [], [], [], [], [], [], [], []
    for bt, zf, rm in pb:
        o = forward(net, bt, False)
        H.append(F.normalize(o["pose"][:, :2], dim=1)); HY.append(bt["head"]); HOK.append(bt["head_ok"]); SP.append(o["pose"][:, 3]); SY.append(bt["lspeed"]); SOK.append(bt["speed_ok"])
        CODE.append(o["code"].flatten(1)); SIM.append(float(similarity_ratio(o["code"], zf, rm, bt["group"])))
    H, HY, HOK, SP, SY, SOK, CODE = (torch.cat(v).cpu().numpy() for v in (H, HY, HOK, SP, SY, SOK, CODE))
    hd = np.degrees(np.arccos(np.clip((H[HOK] * HY[HOK]).sum(1), -1, 1))); se = np.abs(SP[SOK] - SY[SOK]) * d.ss
    print(f"RESULT {tag} heading median {np.median(hd):.1f} deg; speed error {100 * (np.exp(np.median(se)) - 1):.0f}% (bias {np.mean(SP[SOK] - SY[SOK]) * d.ss:+.2f})", flush=True)
    print(f"RESULT {tag} code: same boat 2.4-12 s apart vs different boats, distance ratio {np.mean(SIM):.2f} (1 = no more alike than strangers); "
          f"heading read off the code by a fresh straight-line fit {probe_heading(CODE[HOK], HY[HOK]):.0f} deg (untrained network {probe_init:.0f}; chance ~90)", flush=True)
    mv, tc = [], []
    for bt, _, _ in pb[:6]:
        o0 = forward(net, bt, False); h = F.normalize(o0["pose"][:, :2], dim=1); o1 = forward(net, bt, False, head_override=-h)
        mv.append(((o1["kp"][..., :2] - o0["kp"][..., :2]).norm(dim=-1) * 224)[bt["vis"]]); tc.append(cs(o1["tok"], o0["tok"])[bt["boat"]])
    print(f"RESULT {tag} turning the heading register 180 deg moves the rebuilt keypoints {torch.cat(mv).median():.1f} px (v5 18.9, v6 11.3); "
          f"boat tokens cosine to before {torch.cat(tc).mean():.3f}", flush=True)
    net.train()


def main() -> None:
    sd, prefix = sys.argv[1:3]; steps = int(sys.argv[3]) if len(sys.argv) > 3 else 12000
    torch.manual_seed(0); rng = np.random.default_rng(0); d = Data6(sd); smp = PairSampler(d, d.train_groups)
    sub = np.sort(rng.choice(d.train, 3000, replace=False)); bt0 = d.batch(sub)
    mean_tok = (bt0["tok"].float() * bt0["boat"][..., None]).sum(0) / bt0["boat"].float().sum(0)[:, None].clamp_min(1); del bt0
    net = Proto8(mean_tok).to(DEV); ema = copy.deepcopy(net).eval()
    for p in ema.parameters():
        p.requires_grad = False
    with torch.no_grad():                                                       # probe baseline: untrained network
        net.eval(); X, Y = [], []
        for _ in range(10):
            bt, _, _ = PairSampler(d, d.test_groups)(np.random.default_rng(1)); o = forward(net, bt, False); k = bt["head_ok"]
            X.append(o["code"].flatten(1)[k].cpu()); Y.append(bt["head"][k].cpu())
        probe_init = probe_heading(torch.cat(X).numpy(), torch.cat(Y).numpy()); net.train()
    print(f"RESULT train {len(d.train)} crops / {len(smp.clips)} clips; {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M parameters; "
          f"untrained code reads heading to {probe_init:.0f} deg", flush=True)
    opt = torch.optim.AdamW(net.parameters(), 1.5e-4, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1.5e-4, total_steps=steps, pct_start=0.1); t0 = time.time()
    for step in range(steps):
        bt, zf, rm = smp(rng)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = forward(net, bt, True)
        loss, st = losses(o, bt, zf, rm, net.tok_base)
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        with torch.no_grad():
            dec = min(0.999, (1 + step) / (10 + step))
            for pe, pn in zip(ema.parameters(), net.parameters()):
                pe.mul_(dec).add_(pn.detach(), alpha=1 - dec)
        if step % 500 == 0:
            print(f"RESULT step {step}: loss {float(loss):.3f}  " + "  ".join(f"{k} {v:.3f}" for k, v in st.items()) + f"  {time.time() - t0:.0f}s", flush=True)
        if (step + 1) % 2000 == 0:
            path = f"{prefix}_s{step + 1:05d}.pt"
            torch.save(dict(state=ema.state_dict(), live=net.state_dict(), step=step + 1), path)
            score(ema, d, f"step {step + 1}", probe_init); print(f"RESULT saved {path} (averaged weights)", flush=True)


if __name__ == "__main__":
    main()
