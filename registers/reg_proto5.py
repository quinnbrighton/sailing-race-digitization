"""Register prototype v5 = v4 (reg_proto4.py, kept unchanged) + LATENT SWAP: each crop is rebuilt from the boat latent of
the SAME boat 2.4-12 s earlier or later, plus its OWN heading, speed, frame and position. A latent from another moment
cannot carry this moment's pose, so pose must come through the pose register (in v4 turning the heading register 180
deg moved the rebuilt keypoints only 2 px: heading had leaked into the latent). Crops whose boat is not in the partner
frame are not rebuilt. Batches: 12 clips x 2 frames. Scored both with the swapped latent and with the crop's own.

v4 description:
Register prototype v4: the registers must be enough to REBUILD the boat's frozen DINO token map and its 49-keypoint
pose map (an autoencoder whose bottleneck is the registers). No boat identity.

  python reg_proto5.py SET_DIR OUT_PREFIX [STEPS]     train on split_v2 train; score + snapshot every 1000 steps

Encoder (as v2): patch tokens + keypoint tokens (identity, xy, DINO feature at the point) + position token + frame
token -> 3-layer transformer -> two register outputs:
  pose register   heading (von Mises: direction + log concentration), log speed (mean + log-variance); given or held
                  out at random, predicted with confidence when held out
  boat latent     64 numbers, NESTED: in training it is cut to its first 4, 8, 16, 32 or 64 numbers at random, so the
                  first numbers carry the most and one run shows how many reconstruction needs
Bottleneck handed to the decoder (5 tokens): boat latent, heading, speed (true when given, else the prediction), frame
(log height, log focal, trusted flag; given from the camera solve, withheld on 15%), position (always given).
Decoder: 256 grid queries + 49 keypoint queries, 3-layer transformer decoder attending ONLY to those 5 tokens ->
the token map as a difference from the average boat token map (cosine; boat tokens weight 1, water 0.1) and the keypoints (L1 on visible points, visibility BCE).

Stability fixes from v2's breakdown (speed bias swung +0.25 -> -0.36 between snapshots because each batch held ~8
clips with shared wind): each batch = 16 frames from 16 DIFFERENT clips; scoring and saving use an exponential moving
average of the weights (0.999, ramped up from 0 so early scores are not half-random); peak learning rate 1.5e-4 with a 10% warm-up.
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

NEST = (4, 8, 16, 32, 64)
mlp = lambda i: nn.Sequential(nn.Linear(i, D), nn.GELU(), nn.Linear(D, D))


class Proto4(nn.Module):
    def __init__(self, mean_tok: torch.Tensor | None = None) -> None:
        super().__init__()
        self.register_buffer("tok_base", mean_tok.clone() if mean_tok is not None else torch.zeros(G * G, DT))   # average boat token map
        self.tok_in = nn.Linear(DT, D); self.tok_pos = nn.Parameter(torch.randn(G * G, D) * 0.02); self.boat_flag = nn.Parameter(torch.zeros(2, D))
        self.kp_id = nn.Parameter(torch.randn(NK, D) * 0.02); self.kp_xy = mlp(2); self.kp_feat = nn.Linear(DT, D)
        self.pos_in, self.frame_in = mlp(3), mlp(3); self.frame_held = nn.Parameter(torch.zeros(D))
        self.query = nn.Parameter(torch.randn(2, D) * 0.02)                    # pose, boat latent
        self.give_pose = nn.Linear(3, D); self.pose_held = nn.Parameter(torch.zeros(D))
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(D, 8, 4 * D, 0.1, batch_first=True, norm_first=True), 3)
        self.pose_out, self.latent_out = nn.Linear(D, 5), nn.Linear(D, 64)
        self.z_in, self.head_in, self.speed_in = nn.Linear(64, D), mlp(2), mlp(1)
        self.mem_type = nn.Parameter(torch.randn(5, D) * 0.02)
        self.dec_q = nn.Parameter(torch.randn(G * G + NK, D) * 0.02)
        self.dec = nn.TransformerDecoder(nn.TransformerDecoderLayer(D, 8, 4 * D, 0.1, batch_first=True, norm_first=True), 3)
        self.tok_out, self.kp_out = nn.Linear(D, DT), nn.Linear(D, 3)
        nn.init.zeros_(self.tok_out.weight); nn.init.zeros_(self.tok_out.bias)      # step 0 = the average map; learning goes into the difference

    def encode(self, tok, kp, vis, boat, pos, fval, fgiven, pval, pgiven, use_kp, use_tok):
        b = len(tok)
        t = self.tok_in(tok.float()) + self.tok_pos + self.boat_flag[boat.long()]
        samp = F.grid_sample(tok.float().transpose(1, 2).reshape(b, DT, G, G), (kp * 2 - 1).view(b, NK, 1, 2), align_corners=False)[..., 0].transpose(1, 2)
        k = self.kp_id + self.kp_xy(kp) + self.kp_feat(samp)
        q = self.query.expand(b, -1, -1).clone()
        q[:, 0] += pgiven[:, None] * self.give_pose(pval) + (1 - pgiven[:, None]) * self.pose_held
        fr = fgiven[:, None] * self.frame_in(fval) + (1 - fgiven[:, None]) * self.frame_held
        ps = self.pos_in(pos)
        seq = torch.cat([q, ps[:, None], fr[:, None], k, t], 1)
        z0 = torch.zeros(b, 4, dtype=torch.bool, device=tok.device)
        h = self.enc(seq, src_key_padding_mask=torch.cat([z0, ~(vis & use_kp[:, None]), (~use_tok[:, None]).expand(b, G * G)], 1))
        return self.pose_out(h[:, 0]), self.latent_out(h[:, 1]), fr, ps

    def decode(self, z, head, lspeed, fr, ps):
        mem = torch.stack([self.z_in(z), self.head_in(head), self.speed_in(lspeed[:, None]), fr, ps], 1) + self.mem_type
        o = self.dec(self.dec_q.expand(len(z), -1, -1), mem)
        return self.tok_base + self.tok_out(o[:, :G * G]), self.kp_out(o[:, G * G:])


def forward(net: Proto4, bt: dict, train: bool, mode: str = "both", frame: str = "given", k: int = 64,
            head_override: torch.Tensor | None = None, frame_shift: float = 0.0, z_from: torch.Tensor | None = None) -> dict:
    b = len(bt["tok"]); dev = bt["tok"].device
    fval = torch.cat([bt["frame"], bt["frame_ok"].float()[:, None]], 1); fval[:, 0] += frame_shift
    pval = torch.cat([bt["head"], bt["lspeed"][:, None]], 1)
    if train:
        gs = torch.unique(bt["group"]); fgiven = (torch.rand(len(gs), device=dev) >= 0.15)[torch.searchsorted(gs, bt["group"])].float()
        pgiven = (torch.rand(b, device=dev) < 0.5).float() * bt["head_ok"].float()
        u = torch.rand(b, device=dev); use_kp = ~((u < 0.25) | (u > 0.9)); use_tok = ~(((u >= 0.25) & (u < 0.5)) | (u > 0.9))
        ks = torch.tensor(NEST, device=dev)[torch.randint(len(NEST), (b,), device=dev)]
    else:
        fgiven = torch.full((b,), 1.0 if frame == "given" else 0.0, device=dev); pgiven = torch.zeros(b, device=dev)
        use_kp = torch.full((b,), mode in ("both", "kp"), dtype=torch.bool, device=dev); use_tok = torch.full((b,), mode in ("both", "tok"), dtype=torch.bool, device=dev)
        ks = torch.full((b,), k, device=dev)
    pose, z, fr, ps = net.encode(bt["tok"], bt["kp"], bt["vis"], bt["boat"], bt["pos"], fval, fgiven, pval, pgiven, use_kp, use_tok)
    z = z * (torch.arange(64, device=dev)[None] < ks[:, None]).float()
    if z_from is not None:
        z = z[z_from]                                    # the partner frame's latent of the same boat
    hp, sp = F.normalize(pose[:, :2].float(), dim=1), pose[:, 3].float()
    use_h = (pgiven * bt["head_ok"].float())[:, None]; use_s = pgiven * bt["speed_ok"].float()
    head = use_h * bt["head"] + (1 - use_h) * hp; ls = use_s * bt["lspeed"] + (1 - use_s) * sp
    if head_override is not None:
        head = head_override
    tok_hat, kp_hat = net.decode(z, head, ls, fr, ps)
    return dict(pose=pose.float(), tok=tok_hat.float(), kp=kp_hat.float(), pgiven=pgiven)


def losses(o: dict, bt: dict, rm: torch.Tensor) -> tuple[torch.Tensor, dict]:
    w = lambda v, m: (v * m).sum() / m.sum().clamp_min(1)
    cos = F.cosine_similarity(o["tok"], bt["tok"].float(), dim=-1); wt = (0.1 + 0.9 * bt["boat"].float()) * rm[:, None]
    l_tok = ((1 - cos) * wt).sum() / wt.sum().clamp_min(1)
    vis = bt["vis"].float() * rm[:, None]; l_kp = 10 * w((o["kp"][..., :2] - bt["kp"]).abs().sum(-1), vis) + 0.1 * F.binary_cross_entropy_with_logits(o["kp"][..., 2], vis)
    hp = 1 - o["pgiven"]
    l_h = w(vm_nll(o["pose"][:, :3], bt["head"]), hp * bt["head_ok"].float()); l_s = w(gauss_nll(o["pose"][:, 3:5], bt["lspeed"][:, None]), hp * bt["speed_ok"].float())
    return l_tok + l_kp + l_h + l_s, dict(tokens=float(l_tok), keypoints=float(l_kp), heading=float(l_h), speed=float(l_s))


class PairSampler:
    """n clips x 2 frames 2.4-12 s apart (all boats, at most 10 per frame); z_from maps each crop to the same boat's crop
    in the other frame (itself when the boat is missing there); rm = 1 where a partner exists."""
    def __init__(self, d: Data, groups: list[int]) -> None:
        self.d = d; gs = set(groups)
        self.by = {c: [g for _, g in lst if g in gs] for c, lst in d.by_clip.items()}; self.by = {c: v for c, v in self.by.items() if len(v) > 1}
        self.clips = sorted(self.by)

    def __call__(self, rng: np.random.Generator, n: int = 12) -> tuple[dict, torch.Tensor, torch.Tensor]:
        A, B = [], []
        for c in rng.choice(len(self.clips), min(n, len(self.clips)), replace=False):
            lst = self.by[self.clips[c]]; p = int(rng.integers(len(lst)))
            q = int(np.clip(p + rng.choice([-15, -12, -9, -6, -3, 3, 6, 9, 12, 15]), 0, len(lst) - 1))
            if q == p:
                q = p + 1 if p + 1 < len(lst) else p - 1
            A += self.d.groups[lst[p]][:10]; B += self.d.groups[lst[q]][:10]
        idx = np.array(A + B); na = len(A); tr = self.d.track[idx]; zf = np.arange(len(idx))
        pa = {t: i for i, t in enumerate(tr[:na])}; pb = {t: na + i for i, t in enumerate(tr[na:])}
        for i in range(len(idx)):
            zf[i] = pb.get(tr[i], i) if i < na else pa.get(tr[i], i)
        zf_t = torch.from_numpy(zf).to(DEV)
        return self.d.batch(idx), zf_t, (zf_t != torch.arange(len(idx), device=DEV)).float()


class Sampler:
    """16 frames from 16 different clips per batch (all boats of each frame, at most 10)."""
    def __init__(self, d: Data, groups: list[int]) -> None:
        self.d = d; self.by = {}
        for g in groups:
            self.by.setdefault(d.clip[d.groups[g][0]], []).append(g)
        self.clips = sorted(self.by)

    def __call__(self, rng: np.random.Generator, n: int = 16) -> dict:
        cs = rng.choice(len(self.clips), min(n, len(self.clips)), replace=False)
        idx = sum([self.d.groups[self.by[self.clips[c]][rng.integers(len(self.by[self.clips[c]]))]][:10] for c in cs], [])
        return self.d.batch(np.array(idx))


@torch.no_grad()
def score(net: Proto4, d: Data, tag: str, mean_tok: torch.Tensor, mean_kp: torch.Tensor) -> None:
    net.eval(); rng = np.random.default_rng(1); psm = PairSampler(d, d.test_groups); pb = [psm(rng) for _ in range(10)]; bts = [p[0] for p in pb]
    cs = lambda a, b_: F.cosine_similarity(a, b_.float(), dim=-1)
    # baselines: average token map / average keypoint layout from training crops
    bb = [cs(mean_tok.expand_as(bt["tok"]), bt["tok"]) for bt in bts]; mb = torch.cat([bb_[bt["boat"]] for bb_, bt in zip(bb, bts)]).mean()
    kb = torch.cat([((mean_kp.expand_as(bt["kp"]) - bt["kp"]).norm(dim=-1) * 224)[bt["vis"]] for bt in bts]).median()
    print(f"RESULT {tag} baselines: average token map, boat-token cosine {mb:.3f}; average keypoint layout, median error {kb:.1f} px of 224", flush=True)
    for mode, frame, ks, swap in (("both", "given", NEST, True), ("both", "given", (64,), False), ("tok", "given", (64,), True), ("kp", "given", (64,), True),
                                  ("geom", "given", (64,), True), ("both", "withheld", (64,), True)):
        for k in ks:
            ct, cc, cw, ke, H, K, HY, HOK, SP, SY, SSD, SOK = [], [], [], [], [], [], [], [], [], [], [], []
            for bt, zf, rm in pb:
                o = forward(net, bt, False, mode, frame, k, z_from=zf if swap else None); c = cs(o["tok"], bt["tok"]); keep = rm.bool()[:, None]
                bt = {**bt, "boat": bt["boat"] & keep, "vis": bt["vis"] & keep}
                cen = cs(o["tok"] - mean_tok, bt["tok"].float() - mean_tok); cc.append(cen[bt["boat"]])
                ct.append(c[bt["boat"]]); cw.append(c[~bt["boat"]]); ke.append(((o["kp"][..., :2] - bt["kp"]).norm(dim=-1) * 224)[bt["vis"]])
                H.append(F.normalize(o["pose"][:, :2], dim=1)); K.append(o["pose"][:, 2]); HY.append(bt["head"]); HOK.append(bt["head_ok"])
                SP.append(o["pose"][:, 3]); SSD.append(torch.exp(0.5 * o["pose"][:, 4].clamp(-6, 6))); SY.append(bt["lspeed"]); SOK.append(bt["speed_ok"])
            ct, cc, cw, ke = torch.cat(ct), torch.cat(cc), torch.cat(cw), torch.cat(ke)
            line = f"RESULT {tag} [{mode:4s}, frame {frame:8s}, latent {k:2d}, {'SWAPPED' if swap else 'own    '}]"
            print(f"{line} rebuilt token map: boat-token cosine {ct.mean():.3f} (boat-specific part, average map removed: {cc.mean():.3f}), water {cw.mean():.3f}; rebuilt keypoints: median error {ke.median():.1f} px", flush=True)
            if k == 64:
                H, K, HY, HOK, SP, SY, SSD, SOK = (torch.cat(v).cpu().numpy() for v in (H, K, HY, HOK, SP, SY, SSD, SOK))
                hd = np.degrees(np.arccos(np.clip((H[HOK] * HY[HOK]).sum(1), -1, 1))); conf = K[HOK] >= np.median(K[HOK])
                se = np.abs(SP[SOK] - SY[SOK]) * d.ss; st = np.abs(SY[SOK]) * d.ss
                print(f"{line} heading median {np.median(hd):.1f} deg (confident half {np.median(hd[conf]):.0f} vs {np.median(hd[~conf]):.0f}); speed error {100 * (np.exp(np.median(se)) - 1):.0f}% (average guess {100 * (np.exp(np.median(st)) - 1):.0f}%), bias {np.mean(SP[SOK] - SY[SOK]) * d.ss:+.2f}", flush=True)
    # interpretability: turn the heading register and watch the rebuilt pose map
    bt, zf, _ = pb[0]; o0 = forward(net, bt, False, z_from=zf); h = o0["pose"][:, :2]; h = F.normalize(h, dim=1)
    for ang in (90, 180):
        a = np.radians(ang); rot = torch.stack([h[:, 0] * np.cos(a) - h[:, 1] * np.sin(a), h[:, 0] * np.sin(a) + h[:, 1] * np.cos(a)], 1)
        o1 = forward(net, bt, False, head_override=rot, z_from=zf)
        mv = ((o1["kp"][..., :2] - o0["kp"][..., :2]).norm(dim=-1) * 224)[bt["vis"]].median(); tc = cs(o1["tok"], o0["tok"])[bt["boat"]].mean()
        print(f"RESULT {tag} turning the heading register {ang} deg moves the rebuilt keypoints by a median {mv:.1f} px and changes the boat tokens to cosine {tc:.3f} of before", flush=True)
    o2 = forward(net, bt, False, frame_shift=float(np.log(1.3) / d.fs[0]), z_from=zf)
    print(f"RESULT {tag} a given height 30% too high moves the rebuilt keypoints by a median {((o2['kp'][..., :2] - o0['kp'][..., :2]).norm(dim=-1) * 224)[bt['vis']].median():.1f} px", flush=True)
    net.train()


def main() -> None:
    sd, prefix = sys.argv[1:3]; steps = int(sys.argv[3]) if len(sys.argv) > 3 else 6000
    torch.manual_seed(0); rng = np.random.default_rng(0); d = Data(sd); smp = PairSampler(d, d.train_groups)
    sub = np.sort(rng.choice(d.train, 3000, replace=False)); bt0 = d.batch(sub)
    mean_tok = (bt0["tok"].float() * bt0["boat"][..., None]).sum(0) / bt0["boat"].float().sum(0)[:, None].clamp_min(1)
    vis = bt0["vis"].float()[..., None]; mean_kp = (bt0["kp"] * vis).sum(0) / vis.sum(0).clamp_min(1); del bt0
    print(f"RESULT train {len(d.train)} crops / {len(smp.clips)} clips; test {len(d.test)} crops", flush=True)
    net = Proto4(mean_tok).to(DEV); ema = copy.deepcopy(net).eval()
    for p in ema.parameters():
        p.requires_grad = False
    print(f"RESULT {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M parameters", flush=True)
    opt = torch.optim.AdamW(net.parameters(), 1.5e-4, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1.5e-4, total_steps=steps, pct_start=0.1); t0 = time.time()
    for step in range(steps):
        bt, zf, rm = smp(rng)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = forward(net, bt, True, z_from=zf)
        loss, st = losses(o, bt, rm)
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        with torch.no_grad():
            dec = min(0.999, (1 + step) / (10 + step))          # warm-up: early on the average follows the live weights
            for pe, pn in zip(ema.parameters(), net.parameters()):
                pe.mul_(dec).add_(pn.detach(), alpha=1 - dec)
        if step % 500 == 0:
            print(f"RESULT step {step}: loss {float(loss):.3f}  " + "  ".join(f"{k} {v:.3f}" for k, v in st.items()) + f"  {time.time() - t0:.0f}s", flush=True)
        if (step + 1) % 1000 == 0:
            path = f"{prefix}_s{step + 1:05d}.pt"
            torch.save(dict(state=ema.state_dict(), live=net.state_dict(), step=step + 1, norm=dict(fm=d.fm, fs=d.fs, sm=d.sm, ss=d.ss, pm=d.pm, ps=d.ps)), path)
            score(ema, d, f"step {step + 1}", mean_tok, mean_kp); print(f"RESULT saved {path} (averaged weights)", flush=True)


if __name__ == "__main__":
    main()
