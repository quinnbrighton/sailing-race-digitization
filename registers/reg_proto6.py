"""Register prototype v6 (v5 = reg_proto5.py, kept unchanged).

  python reg_proto6.py SET_DIR OUT_PREFIX [STEPS]     train on split_v2 train; score + snapshot every 1000 steps

Changes from v5:
  Token map (v5 rebuilt only ~8% of the real boat-token variation, a shrunken generic blob):
    - boat latent is a 4 x 4 GRID of codes (16 cells x up to 16 numbers, nested over the numbers per cell), swapped from
      the same boat 2.4-12 s away as in v5, so layout survives the bottleneck
    - a small "this moment" code (up to 8 numbers, nested; zero on 1 in 4 crops) from the crop itself, for appearance
      that belongs to this frame only
    - squared error on the boat-specific part relative to its real spread, so rebuilt differences have the real SIZE
      (cosine and contrastive losses ignore length; without this the first try shrank them to 7% of real)
    - contrastive token loss: each rebuilt token (average map removed) must be closer to its own real token than to the
      other boats' tokens at the same grid position
  Height scale (in v1-v5 the frame register was ignored: every target is crop-normalised, so nothing needed scale):
    - the frame register is PREDICTED again (log drone height, log focal; mean + log-variance), held out per frame at
      random (given otherwise), trained only on trusted (self-consistent) clips
    - from pixel-size evidence that pins distance: box height in frame pixels, mast (luff) length in frame pixels from
      the keypoints, crop zoom, and position in the frame (depression angle), plus the image
    - cross-boat attention: the frame evidence of all boats in one video frame attends to each other (masked to the frame)
    - scored against guessing the average and against a geometry-only fit on the same pixel features
Kept: pose register (heading von Mises, log speed Gaussian; given or held out), patch + keypoint tokens, modality
dropout, batches of 12 clips x 2 frames, weight averaging with warm-up, peak lr 1.5e-4.
"""
from __future__ import annotations

import copy
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

from reg_proto import DEV, DT, G, NK, D, Data, gauss_nll, vm_nll
from reg_proto5 import PairSampler

GC, LC, MC = 4, 16, 8                       # latent grid side, numbers per cell, moment-code size
NEST_C, NEST_M = (2, 4, 8, 16), (0, 2, 4, 8)
mlp = lambda i: nn.Sequential(nn.Linear(i, D), nn.GELU(), nn.Linear(D, D))
enc_layer = lambda: nn.TransformerEncoderLayer(D, 8, 4 * D, 0.1, batch_first=True, norm_first=True)


class Data6(Data):
    """Adds pixel-scale features: log box height (frame px), log mast/luff length (frame px), log crop side, flag."""
    def __init__(self, sd: str) -> None:
        super().__init__(sd)
        box = np.load(f"{sd}/crops224_labels.npz")["box"]; side = 1.25 * np.maximum(box[:, 2] - box[:, 0], box[:, 3] - box[:, 1])
        med = np.asarray(torch.load(f"{sd}/../kp128/kp.pt", weights_only=False)["med"]); y = (med[:, 1] - med[:, 1].min()) / np.ptp(med[:, 1])
        top = int(np.argmin(y)); low = np.where(y > 0.85)[0]; lo = [int(low[np.argmin(med[low, 0])]), int(low[np.argmax(med[low, 0])])]
        foot = self.kp[:, lo].mean(1); luff = np.linalg.norm(self.kp[:, top] - foot, axis=1) * side
        ok = self.vis[:, top] & self.vis[:, lo].all(1) & (luff > 2)
        luff = np.where(ok, luff, (box[:, 3] - box[:, 1]) * 0.8)
        f = np.stack([np.log(box[:, 3] - box[:, 1]), np.log(luff), np.log(side), ok.astype(np.float32)], 1).astype(np.float32)
        self.scale_raw = f; m, s = f[self.train].mean(0), f[self.train].std(0) + 1e-6; m[3], s[3] = 0, 1
        self.scale = (f - m) / s

    def batch(self, idx: np.ndarray) -> dict:
        bt = super().batch(idx); bt["scale"] = torch.from_numpy(self.scale[idx]).to(DEV); return bt


class Proto6(nn.Module):
    def __init__(self, mean_tok: torch.Tensor | None = None) -> None:
        super().__init__()
        self.register_buffer("tok_base", mean_tok.clone() if mean_tok is not None else torch.zeros(G * G, DT))
        self.tok_in = nn.Linear(DT, D); self.tok_pos = nn.Parameter(torch.randn(G * G, D) * 0.02); self.boat_flag = nn.Parameter(torch.zeros(2, D))
        self.kp_id = nn.Parameter(torch.randn(NK, D) * 0.02); self.kp_xy = mlp(2); self.kp_feat = nn.Linear(DT, D)
        self.pos_in, self.scale_in, self.frame_in = mlp(3), mlp(4), mlp(3); self.frame_held = nn.Parameter(torch.zeros(D))
        self.query = nn.Parameter(torch.randn(3 + GC * GC, D) * 0.02)          # pose, frame, moment, 16 latent cells
        self.give_pose = nn.Linear(3, D); self.pose_held = nn.Parameter(torch.zeros(D))
        self.enc = nn.TransformerEncoder(enc_layer(), 3)
        self.pose_out, self.moment_out, self.latent_out = nn.Linear(D, 5), nn.Linear(D, MC), nn.Linear(D, LC)
        self.cross = enc_layer(); self.frame_out = nn.Sequential(nn.LayerNorm(D), nn.Dropout(0.2), nn.Linear(D, 4))
        self.z_in, self.m_in, self.head_in, self.speed_in = nn.Linear(LC, D), nn.Linear(MC, D), mlp(2), mlp(1)
        self.z_pos = nn.Parameter(torch.randn(GC * GC, D) * 0.02); self.mem_type = nn.Parameter(torch.randn(6, D) * 0.02)
        self.dec_q = nn.Parameter(torch.randn(G * G + NK, D) * 0.02)
        self.dec = nn.TransformerDecoder(nn.TransformerDecoderLayer(D, 8, 4 * D, 0.1, batch_first=True, norm_first=True), 3)
        self.tok_out, self.kp_out = nn.Linear(D, DT), nn.Linear(D, 3)
        nn.init.zeros_(self.tok_out.weight); nn.init.zeros_(self.tok_out.bias)

    def encode(self, bt, fval, fgiven, pval, pgiven, use_kp, use_tok):
        tok, kp = bt["tok"], bt["kp"]; b = len(tok)
        t = self.tok_in(tok.float()) + self.tok_pos + self.boat_flag[bt["boat"].long()]
        samp = F.grid_sample(tok.float().transpose(1, 2).reshape(b, DT, G, G), (kp * 2 - 1).view(b, NK, 1, 2), align_corners=False)[..., 0].transpose(1, 2)
        k = self.kp_id + self.kp_xy(kp) + self.kp_feat(samp)
        q = self.query.expand(b, -1, -1).clone()
        q[:, 0] += pgiven[:, None] * self.give_pose(pval) + (1 - pgiven[:, None]) * self.pose_held
        fr = fgiven[:, None] * self.frame_in(fval) + (1 - fgiven[:, None]) * self.frame_held
        ps, sc = self.pos_in(bt["pos"]), self.scale_in(bt["scale"])
        nq = q.shape[1]
        seq = torch.cat([q, ps[:, None], sc[:, None], fr[:, None], k, t], 1)
        z0 = torch.zeros(b, nq + 3, dtype=torch.bool, device=tok.device)
        h = self.enc(seq, src_key_padding_mask=torch.cat([z0, ~(bt["vis"] & use_kp[:, None]), (~use_tok[:, None]).expand(b, G * G)], 1))
        same = bt["group"][:, None] == bt["group"][None, :]
        fe = self.cross((h[:, 1] + sc + ps)[None], src_mask=~same)[0]           # boats of one frame agree on height / focal
        return dict(pose=self.pose_out(h[:, 0]), frame=self.frame_out(fe), moment=self.moment_out(h[:, 2]),
                    latent=self.latent_out(h[:, 3:3 + GC * GC]), fr=fr, ps=ps, sc=sc)

    def decode(self, z, m, head, lspeed, fr, ps, sc):
        extra = torch.stack([self.m_in(m), self.head_in(head), self.speed_in(lspeed[:, None]), fr, ps, sc], 1) + self.mem_type
        mem = torch.cat([self.z_in(z) + self.z_pos, extra], 1)
        o = self.dec(self.dec_q.expand(len(z), -1, -1), mem)
        return self.tok_base + self.tok_out(o[:, :G * G]), self.kp_out(o[:, G * G:])


def forward(net: Proto6, bt: dict, train: bool, mode: str = "both", frame: str = "withheld", kc: int = LC, km: int = MC,
            head_override: torch.Tensor | None = None, z_from: torch.Tensor | None = None) -> dict:
    b = len(bt["tok"]); dev = bt["tok"].device
    fval = torch.cat([bt["frame"], bt["frame_ok"].float()[:, None]], 1); pval = torch.cat([bt["head"], bt["lspeed"][:, None]], 1)
    if train:
        gs = torch.unique(bt["group"]); fgiven = (torch.rand(len(gs), device=dev) < 0.5)[torch.searchsorted(gs, bt["group"])].float()
        pgiven = (torch.rand(b, device=dev) < 0.5).float() * bt["head_ok"].float()
        u = torch.rand(b, device=dev); use_kp = ~((u < 0.25) | (u > 0.9)); use_tok = ~(((u >= 0.25) & (u < 0.5)) | (u > 0.9))
        kcs = torch.tensor(NEST_C, device=dev)[torch.randint(len(NEST_C), (b,), device=dev)]; kms = torch.tensor(NEST_M, device=dev)[torch.randint(len(NEST_M), (b,), device=dev)]
    else:
        fgiven = torch.full((b,), 1.0 if frame == "given" else 0.0, device=dev); pgiven = torch.zeros(b, device=dev)
        use_kp = torch.full((b,), mode in ("both", "kp"), dtype=torch.bool, device=dev); use_tok = torch.full((b,), mode in ("both", "tok"), dtype=torch.bool, device=dev)
        kcs, kms = torch.full((b,), kc, device=dev), torch.full((b,), km, device=dev)
    e = net.encode(bt, fval, fgiven, pval, pgiven, use_kp, use_tok)
    z = e["latent"] * (torch.arange(LC, device=dev)[None, None] < kcs[:, None, None]).float()
    m = e["moment"] * (torch.arange(MC, device=dev)[None] < kms[:, None]).float()
    if z_from is not None:
        z = z[z_from]                                                           # appearance grid of the same boat, other moment
    pose = e["pose"].float(); hp, sp = F.normalize(pose[:, :2], dim=1), pose[:, 3]
    use_h = (pgiven * bt["head_ok"].float())[:, None]; use_s = pgiven * bt["speed_ok"].float()
    head = use_h * bt["head"] + (1 - use_h) * hp if head_override is None else head_override
    tok_hat, kp_hat = net.decode(z, m, head, use_s * bt["lspeed"] + (1 - use_s) * sp, e["fr"], e["ps"], e["sc"])
    return dict(pose=pose, frame=e["frame"].float(), tok=tok_hat.float(), kp=kp_hat.float(), pgiven=pgiven, fgiven=fgiven)


def contrast_tokens(tok_hat: torch.Tensor, tok: torch.Tensor, base: torch.Tensor, boat: torch.Tensor, keep: torch.Tensor, n_pos: int = 48) -> torch.Tensor:
    """At random grid positions: rebuilt token (average removed) vs every crop's real token at that position."""
    r = F.normalize(tok_hat - base, dim=-1); t = F.normalize(tok.float() - base, dim=-1); ok = boat & keep[:, None]
    ls = []
    for p in torch.randperm(G * G, device=tok.device)[:n_pos]:
        rows = ok[:, p].nonzero()[:, 0]
        if len(rows) < 4:
            continue
        lg = r[rows, p] @ t[rows, p].T / 0.1
        ls.append(F.cross_entropy(lg, torch.arange(len(rows), device=tok.device)))
    return torch.stack(ls).mean() if ls else tok_hat.sum() * 0


def losses(o: dict, bt: dict, rm: torch.Tensor, base: torch.Tensor) -> tuple[torch.Tensor, dict]:
    w = lambda v, m: (v * m).sum() / m.sum().clamp_min(1)
    cos = F.cosine_similarity(o["tok"], bt["tok"].float(), dim=-1); wt = (0.1 + 0.9 * bt["boat"].float()) * rm[:, None]
    l_tok = ((1 - cos) * wt).sum() / wt.sum().clamp_min(1)
    l_con = contrast_tokens(o["tok"], bt["tok"], base, bt["boat"], rm.bool())
    m_ = bt["boat"] & rm.bool()[:, None]; real_c = bt["tok"].float() - base          # size too: squared error on the boat-specific part,
    l_mse = ((o["tok"] - base - real_c)[m_] ** 2).sum(-1).mean() / (real_c[m_] ** 2).sum(-1).mean().clamp_min(1e-6)   # relative to the real spread
    vis = bt["vis"].float() * rm[:, None]
    l_kp = 10 * w((o["kp"][..., :2] - bt["kp"]).abs().sum(-1), vis) + 0.1 * F.binary_cross_entropy_with_logits(o["kp"][..., 2], bt["vis"].float())
    hp = 1 - o["pgiven"]
    l_h = w(vm_nll(o["pose"][:, :3], bt["head"]), hp * bt["head_ok"].float()); l_s = w(gauss_nll(o["pose"][:, 3:5], bt["lspeed"][:, None]), hp * bt["speed_ok"].float())
    l_f = w(gauss_nll(o["frame"], bt["frame"]), (1 - o["fgiven"]) * bt["frame_ok"].float())
    return l_tok + 0.5 * l_con + l_mse + l_kp + l_h + l_s + l_f, dict(tokens=float(l_tok), contrast=float(l_con), size=float(l_mse), keypoints=float(l_kp), heading=float(l_h), speed=float(l_s), frame=float(l_f))


def geometry_baseline(d: Data6) -> tuple[np.ndarray, np.ndarray]:
    """Ridge from pixel features alone (box px, luff px, crop side, flag, position) to log height / log focal, per crop."""
    x = np.concatenate([d.scale, d.pos], 1); x = np.concatenate([x, x ** 2], 1)
    tr = d.train[d.frame_ok[d.train]]; mu, sd = x[tr].mean(0), x[tr].std(0) + 1e-6; a = (x - mu) / sd
    w = np.linalg.solve(a[tr].T @ a[tr] + 1.0 * np.eye(a.shape[1]), a[tr].T @ d.frame[tr]); return a @ w, d.frame


@torch.no_grad()
def score(net: Proto6, d: Data6, tag: str, geo: np.ndarray) -> None:
    net.eval(); rng = np.random.default_rng(1); pb = [PairSampler(d, d.test_groups)(rng) for _ in range(10)]
    cs = lambda a, b_: F.cosine_similarity(a, b_.float(), dim=-1); base = net.tok_base
    for mode, kc, km, swap in ([("both", c, MC, True) for c in NEST_C] + [("both", LC, m, True) for m in NEST_M[:-1]] + [("both", LC, MC, False), ("tok", LC, MC, True), ("kp", LC, MC, True), ("geom", LC, MC, True)]):
        CC, VE_num, VE_den, DIF_r, DIF_b, NR, NB, KE = [], 0.0, 0.0, [], [], [], [], []
        for bt, zf, rm in pb:
            o = forward(net, bt, False, mode, "withheld", kc, km, z_from=zf if swap else None); keep = rm.bool()[:, None]; m = bt["boat"] & keep
            real, reb = bt["tok"].float() - base, o["tok"] - base
            CC.append(cs(reb, real)[m]); r_, p_ = real[m], reb[m]; VE_num += float(((r_ - p_) ** 2).sum()); VE_den += float(((r_ - r_.mean(0)) ** 2).sum())
            j = torch.randperm(len(real), device=DEV); both = m & m[j]; DIF_r.append(cs(real, real[j])[both]); DIF_b.append(cs(reb, reb[j])[both])
            NR.append(real[m].norm(dim=-1)); NB.append(reb[m].norm(dim=-1)); KE.append(((o["kp"][..., :2] - bt["kp"]).norm(dim=-1) * 224)[bt["vis"] & keep])
        lab = f"RESULT {tag} [{mode:4s}, grid {kc:2d}/cell, moment {km}, {'SWAPPED' if swap else 'own    '}]"
        print(f"{lab} tokens: boat-specific cosine {torch.cat(CC).mean():.3f}, real variation reproduced {1 - VE_num / VE_den:.1%}, size {torch.cat(NB).mean() / torch.cat(NR).mean():.2f} of real, "
              f"two different boats look alike {torch.cat(DIF_b).mean():.3f} (real {torch.cat(DIF_r).mean():.3f}); keypoints {torch.cat(KE).median():.1f} px", flush=True)
    # pose, frame and the heading-turn check on full test frames
    F_, FY, FOK, H, K, HY, HOK, SP, SY, SOK = [], [], [], [], [], [], [], [], [], []
    for bt, zf, rm in pb:
        o = forward(net, bt, False, z_from=zf); F_.append(o["frame"]); FY.append(bt["frame"]); FOK.append(bt["frame_ok"])
        H.append(F.normalize(o["pose"][:, :2], dim=1)); K.append(o["pose"][:, 2]); HY.append(bt["head"]); HOK.append(bt["head_ok"])
        SP.append(o["pose"][:, 3]); SY.append(bt["lspeed"]); SOK.append(bt["speed_ok"])
    F_, FY, FOK, H, K, HY, HOK, SP, SY, SOK = (torch.cat(v).cpu().numpy() for v in (F_, FY, FOK, H, K, HY, HOK, SP, SY, SOK))
    test_ok = d.test[d.frame_ok[d.test]]; geo_err = np.abs(geo[test_ok] - d.frame[test_ok])
    for q, nm in enumerate(("height", "focal")):
        e = np.abs(F_[FOK, q] - FY[FOK, q]); sdv = np.exp(0.5 * np.clip(F_[FOK, 2 + q], -6, 6)); pct = lambda v: 100 * (np.exp(np.median(v) * d.fs[q]) - 1)
        print(f"RESULT {tag} {nm} register (held out, with the other boats): median error {pct(e):.0f}% | guess the average {pct(np.abs(FY[FOK, q])):.0f}% | geometry-only fit {pct(geo_err[:, q]):.0f}%; "
              f"confidence-error corr {spearmanr(sdv, e).correlation:+.2f}, 68% interval covers {np.mean(e <= sdv):.0%}", flush=True)
    hd = np.degrees(np.arccos(np.clip((H[HOK] * HY[HOK]).sum(1), -1, 1))); se = np.abs(SP[SOK] - SY[SOK]) * d.ss
    print(f"RESULT {tag} heading median {np.median(hd):.1f} deg; speed error {100 * (np.exp(np.median(se)) - 1):.0f}% (bias {np.mean(SP[SOK] - SY[SOK]) * d.ss:+.2f})", flush=True)
    bt, zf, _ = pb[0]; o0 = forward(net, bt, False, z_from=zf); h = F.normalize(o0["pose"][:, :2], dim=1)
    rot = torch.stack([-h[:, 0], -h[:, 1]], 1); o1 = forward(net, bt, False, head_override=rot, z_from=zf)
    print(f"RESULT {tag} turning the heading register 180 deg moves the rebuilt keypoints {((o1['kp'][..., :2] - o0['kp'][..., :2]).norm(dim=-1) * 224)[bt['vis']].median():.1f} px; boat tokens cosine to before {cs(o1['tok'], o0['tok'])[bt['boat']].mean():.3f}", flush=True)
    net.train()


def main() -> None:
    sd, prefix = sys.argv[1:3]; steps = int(sys.argv[3]) if len(sys.argv) > 3 else 6000
    torch.manual_seed(0); rng = np.random.default_rng(0); d = Data6(sd); smp = PairSampler(d, d.train_groups)
    sub = np.sort(rng.choice(d.train, 3000, replace=False)); bt0 = d.batch(sub)
    mean_tok = (bt0["tok"].float() * bt0["boat"][..., None]).sum(0) / bt0["boat"].float().sum(0)[:, None].clamp_min(1); del bt0
    geo, _ = geometry_baseline(d)
    print(f"RESULT train {len(d.train)} crops / {len(smp.clips)} clips; luff length measured on {d.scale_raw[:, 3].mean():.0%} of crops", flush=True)
    net = Proto6(mean_tok).to(DEV); ema = copy.deepcopy(net).eval()
    for p in ema.parameters():
        p.requires_grad = False
    print(f"RESULT {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M parameters", flush=True)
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
        if (step + 1) % 1000 == 0:
            path = f"{prefix}_s{step + 1:05d}.pt"
            torch.save(dict(state=ema.state_dict(), live=net.state_dict(), step=step + 1), path)
            score(ema, d, f"step {step + 1}", geo); print(f"RESULT saved {path} (averaged weights)", flush=True)


if __name__ == "__main__":
    main()
