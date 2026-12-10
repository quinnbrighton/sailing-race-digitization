"""Register prototype v7 = v6 (reg_proto6.py, unchanged) with:

  python reg_proto7.py SET_DIR OUT_PREFIX [STEPS]      default 12000 steps; score + snapshot every 2000

  - NO frame register: no height / focal prediction and no frame input (never used for the rebuild: crops are scaled
    to the boat, so nothing needs metric scale; the camera solve owns height). Position + pixel size stay given.
  - the "this moment" code may not carry pose: an adversary predicts heading and speed from it and the encoder is
    trained to defeat it (gradient reversal). In v6 a straight line read heading off the code to 26 deg and turning
    the heading register 180 deg moved the keypoints only 11 px (v5: 19 px).
  - 12000 steps (v6 token reproduction was still rising steeply at 6000).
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
from reg_proto import DEV, G, NK, gauss_nll, vm_nll
from reg_proto5 import PairSampler
from reg_proto6 import LC, MC, NEST_C, NEST_M, Data6, Proto6, contrast_tokens

D = v6.D


class Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g: torch.Tensor) -> torch.Tensor:
        return -g


class Proto7(Proto6):
    def __init__(self, mean_tok: torch.Tensor | None = None) -> None:
        super().__init__(mean_tok)
        del self.frame_in, self.frame_held, self.cross, self.frame_out
        self.mem_type = nn.Parameter(torch.randn(5, D) * 0.02)
        self.adv = nn.Sequential(nn.Linear(MC, D), nn.GELU(), nn.Linear(D, D), nn.GELU(), nn.Linear(D, 3))   # heading (2) + log speed

    def encode(self, bt: dict, pval: torch.Tensor, pgiven: torch.Tensor, use_kp: torch.Tensor, use_tok: torch.Tensor) -> dict:
        tok, kp = bt["tok"], bt["kp"]; b = len(tok)
        t = self.tok_in(tok.float()) + self.tok_pos + self.boat_flag[bt["boat"].long()]
        samp = F.grid_sample(tok.float().transpose(1, 2).reshape(b, v6.DT, G, G), (kp * 2 - 1).view(b, NK, 1, 2), align_corners=False)[..., 0].transpose(1, 2)
        k = self.kp_id + self.kp_xy(kp) + self.kp_feat(samp)
        q = self.query.expand(b, -1, -1).clone()
        q[:, 0] += pgiven[:, None] * self.give_pose(pval) + (1 - pgiven[:, None]) * self.pose_held
        ps, sc = self.pos_in(bt["pos"]), self.scale_in(bt["scale"])
        seq = torch.cat([q, ps[:, None], sc[:, None], k, t], 1); nq = q.shape[1]
        z0 = torch.zeros(b, nq + 2, dtype=torch.bool, device=tok.device)
        h = self.enc(seq, src_key_padding_mask=torch.cat([z0, ~(bt["vis"] & use_kp[:, None]), (~use_tok[:, None]).expand(b, G * G)], 1))
        return dict(pose=self.pose_out(h[:, 0]), moment=self.moment_out(h[:, 2]), latent=self.latent_out(h[:, 3:3 + v6.GC * v6.GC]), ps=ps, sc=sc)

    def decode(self, z, m, head, lspeed, ps, sc):
        extra = torch.stack([self.m_in(m), self.head_in(head), self.speed_in(lspeed[:, None]), ps, sc], 1) + self.mem_type
        o = self.dec(self.dec_q.expand(len(z), -1, -1), torch.cat([self.z_in(z) + self.z_pos, extra], 1))
        return self.tok_base + self.tok_out(o[:, :G * G]), self.kp_out(o[:, G * G:])


def forward(net: Proto7, bt: dict, train: bool, mode: str = "both", kc: int = LC, km: int = MC,
            head_override: torch.Tensor | None = None, z_from: torch.Tensor | None = None) -> dict:
    b = len(bt["tok"]); dev = bt["tok"].device
    pval = torch.cat([bt["head"], bt["lspeed"][:, None]], 1)
    if train:
        pgiven = (torch.rand(b, device=dev) < 0.5).float() * bt["head_ok"].float()
        u = torch.rand(b, device=dev); use_kp = ~((u < 0.25) | (u > 0.9)); use_tok = ~(((u >= 0.25) & (u < 0.5)) | (u > 0.9))
        kcs = torch.tensor(NEST_C, device=dev)[torch.randint(len(NEST_C), (b,), device=dev)]; kms = torch.tensor(NEST_M, device=dev)[torch.randint(len(NEST_M), (b,), device=dev)]
    else:
        pgiven = torch.zeros(b, device=dev)
        use_kp = torch.full((b,), mode in ("both", "kp"), dtype=torch.bool, device=dev); use_tok = torch.full((b,), mode in ("both", "tok"), dtype=torch.bool, device=dev)
        kcs, kms = torch.full((b,), kc, device=dev), torch.full((b,), km, device=dev)
    e = net.encode(bt, pval, pgiven, use_kp, use_tok)
    z = e["latent"] * (torch.arange(LC, device=dev)[None, None] < kcs[:, None, None]).float()
    m = e["moment"] * (torch.arange(MC, device=dev)[None] < kms[:, None]).float()
    if z_from is not None:
        z = z[z_from]
    pose = e["pose"].float(); hp, sp = F.normalize(pose[:, :2], dim=1), pose[:, 3]
    use_h = (pgiven * bt["head_ok"].float())[:, None]; use_s = pgiven * bt["speed_ok"].float()
    head = use_h * bt["head"] + (1 - use_h) * hp if head_override is None else head_override
    tok_hat, kp_hat = net.decode(z, m, head, use_s * bt["lspeed"] + (1 - use_s) * sp, e["ps"], e["sc"])
    return dict(pose=pose, tok=tok_hat.float(), kp=kp_hat.float(), pgiven=pgiven, moment=m.float(), adv=net.adv(Reverse.apply(m)).float())


def losses(o: dict, bt: dict, rm: torch.Tensor, base: torch.Tensor) -> tuple[torch.Tensor, dict]:
    w = lambda v, mk: (v * mk).sum() / mk.sum().clamp_min(1)
    cos = F.cosine_similarity(o["tok"], bt["tok"].float(), dim=-1); wt = (0.1 + 0.9 * bt["boat"].float()) * rm[:, None]
    l_tok = ((1 - cos) * wt).sum() / wt.sum().clamp_min(1)
    l_con = contrast_tokens(o["tok"], bt["tok"], base, bt["boat"], rm.bool())
    m_ = bt["boat"] & rm.bool()[:, None]; real_c = bt["tok"].float() - base
    l_mse = ((o["tok"] - base - real_c)[m_] ** 2).sum(-1).mean() / (real_c[m_] ** 2).sum(-1).mean().clamp_min(1e-6)
    vis = bt["vis"].float() * rm[:, None]
    l_kp = 10 * w((o["kp"][..., :2] - bt["kp"]).abs().sum(-1), vis) + 0.1 * F.binary_cross_entropy_with_logits(o["kp"][..., 2], bt["vis"].float())
    hp = 1 - o["pgiven"]
    l_h = w(vm_nll(o["pose"][:, :3], bt["head"]), hp * bt["head_ok"].float()); l_s = w(gauss_nll(o["pose"][:, 3:5], bt["lspeed"][:, None]), hp * bt["speed_ok"].float())
    a = o["adv"]; l_adv = w(1 - F.cosine_similarity(a[:, :2], bt["head"], dim=1), bt["head_ok"].float()) + w((a[:, 2] - bt["lspeed"]) ** 2, bt["speed_ok"].float())
    return (l_tok + 0.5 * l_con + l_mse + l_kp + l_h + l_s + l_adv,
            dict(tokens=float(l_tok), contrast=float(l_con), size=float(l_mse), keypoints=float(l_kp), heading=float(l_h), speed=float(l_s), adversary=float(l_adv)))


@torch.no_grad()
def score(net: Proto7, d: Data6, tag: str) -> None:
    net.eval(); rng = np.random.default_rng(1); pb = [PairSampler(d, d.test_groups)(rng) for _ in range(10)]
    cs = lambda a, b_: F.cosine_similarity(a, b_.float(), dim=-1); base = net.tok_base
    for mode, kc, km, swap in ([("both", c, MC, True) for c in NEST_C] + [("both", LC, m, True) for m in NEST_M[:-1]] + [("both", LC, MC, False), ("tok", LC, MC, True), ("kp", LC, MC, True), ("geom", LC, MC, True)]):
        CC, vn, vd, DR, DB, NR, NB, KE = [], 0.0, 0.0, [], [], [], [], []
        for bt, zf, rm in pb:
            o = forward(net, bt, False, mode, kc, km, z_from=zf if swap else None); keep = rm.bool()[:, None]; m = bt["boat"] & keep
            real, reb = bt["tok"].float() - base, o["tok"] - base
            CC.append(cs(reb, real)[m]); r_, p_ = real[m], reb[m]; vn += float(((r_ - p_) ** 2).sum()); vd += float(((r_ - r_.mean(0)) ** 2).sum())
            j = torch.randperm(len(real), device=DEV); both = m & m[j]; DR.append(cs(real, real[j])[both]); DB.append(cs(reb, reb[j])[both])
            NR.append(real[m].norm(dim=-1)); NB.append(reb[m].norm(dim=-1)); KE.append(((o["kp"][..., :2] - bt["kp"]).norm(dim=-1) * 224)[bt["vis"] & keep])
        print(f"RESULT {tag} [{mode:4s}, grid {kc:2d}/cell, moment {km}, {'SWAPPED' if swap else 'own    '}] tokens: boat-specific cosine {torch.cat(CC).mean():.3f}, "
              f"real variation reproduced {1 - vn / vd:.1%}, size {torch.cat(NB).mean() / torch.cat(NR).mean():.2f} of real, two different boats look alike "
              f"{torch.cat(DB).mean():.3f} (real {torch.cat(DR).mean():.3f}); keypoints {torch.cat(KE).median():.1f} px", flush=True)
    H, HY, HOK, SP, SY, SOK, MX = [], [], [], [], [], [], []
    for bt, zf, rm in pb:
        o = forward(net, bt, False, z_from=zf)
        H.append(F.normalize(o["pose"][:, :2], dim=1)); HY.append(bt["head"]); HOK.append(bt["head_ok"]); SP.append(o["pose"][:, 3]); SY.append(bt["lspeed"]); SOK.append(bt["speed_ok"]); MX.append(o["moment"])
    H, HY, HOK, SP, SY, SOK, MX = (torch.cat(v).cpu().numpy() for v in (H, HY, HOK, SP, SY, SOK, MX))
    hd = np.degrees(np.arccos(np.clip((H[HOK] * HY[HOK]).sum(1), -1, 1))); se = np.abs(SP[SOK] - SY[SOK]) * d.ss
    print(f"RESULT {tag} heading median {np.median(hd):.1f} deg; speed error {100 * (np.exp(np.median(se)) - 1):.0f}% (bias {np.mean(SP[SOK] - SY[SOK]) * d.ss:+.2f})", flush=True)
    X, Y = MX[HOK], HY[HOK]; n = len(X) // 2; A = np.c_[X, np.ones(len(X))]; wv = np.linalg.lstsq(A[:n], Y[:n], rcond=None)[0]
    p = A[n:] @ wv; p /= np.linalg.norm(p, axis=1, keepdims=True) + 1e-9
    print(f"RESULT {tag} heading read off the moment code by a fresh straight-line fit: {np.median(np.degrees(np.arccos(np.clip((p * Y[n:]).sum(1), -1, 1)))):.0f} deg (untrained network: 28, v6: 26; chance ~90)", flush=True)
    for km in (0, 8):
        mv, tc = [], []
        for bt, zf, _ in pb[:6]:
            o0 = forward(net, bt, False, km=km, z_from=zf); h = F.normalize(o0["pose"][:, :2], dim=1); o1 = forward(net, bt, False, km=km, z_from=zf, head_override=-h)
            mv.append(((o1["kp"][..., :2] - o0["kp"][..., :2]).norm(dim=-1) * 224)[bt["vis"]]); tc.append(cs(o1["tok"], o0["tok"])[bt["boat"]])
        print(f"RESULT {tag} moment {km}: turning the heading register 180 deg moves the rebuilt keypoints {torch.cat(mv).median():.1f} px; boat tokens cosine to before {torch.cat(tc).mean():.3f}", flush=True)
    net.train()


def main() -> None:
    sd, prefix = sys.argv[1:3]; steps = int(sys.argv[3]) if len(sys.argv) > 3 else 12000
    torch.manual_seed(0); rng = np.random.default_rng(0); d = Data6(sd); smp = PairSampler(d, d.train_groups)
    sub = np.sort(rng.choice(d.train, 3000, replace=False)); bt0 = d.batch(sub)
    mean_tok = (bt0["tok"].float() * bt0["boat"][..., None]).sum(0) / bt0["boat"].float().sum(0)[:, None].clamp_min(1); del bt0
    net = Proto7(mean_tok).to(DEV); ema = copy.deepcopy(net).eval()
    for p in ema.parameters():
        p.requires_grad = False
    print(f"RESULT train {len(d.train)} crops / {len(smp.clips)} clips; {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M parameters", flush=True)
    opt = torch.optim.AdamW(net.parameters(), 1.5e-4, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1.5e-4, total_steps=steps, pct_start=0.1); t0 = time.time()
    for step in range(steps):
        bt, zf, rm = smp(rng)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = forward(net, bt, True, z_from=zf)
        loss, st = losses(o, bt, rm, net.tok_base)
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
            score(ema, d, f"step {step + 1}"); print(f"RESULT saved {path} (averaged weights)", flush=True)


if __name__ == "__main__":
    main()
