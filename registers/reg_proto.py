"""Register prototype on FROZEN backbone tokens: pose / frame / boat-identity registers that attend to both the sail
keypoints and the full DINO token map, with cross-boat attention for drone height and focal.

  python reg_proto.py cache SET_DIR CLIP_DIR CKPT          token, keypoint and mask caches (new files in SET_DIR)
  python reg_proto.py train SET_DIR OUT.pt [STEPS]         train on split_v2 train, score on split_v2 test

Per crop the network sees (all projected to D):
  patch tokens   256 frozen DINO tokens + 2D position code + boat-mask flag
  keypoint tokens 49 = point identity + (x, y) in the crop + the DINO feature sampled at that point (invisible ones ignored)
  position token  where the boat is in the frame (x, waterline y, log size) -- ALWAYS GIVEN, never predicted
  3 register queries: frame (height, focal), pose (heading, speed), boat (identity)
Frame and pose registers are given (true value added through a linear map) or held out (learned vector) at random;
held-out ones are predicted with a confidence: frame and speed by mean + log-variance, heading by a direction + log
concentration (von Mises). Frame is given or held out per FRAME, never per boat, so no boat can copy it from a
neighbour at test. Boat identity: a 64-d code, InfoNCE between two nearby frames of the same clip (the other boats in
those frames are the negatives). Cross-boat: the frame-register outputs of all boats in one video frame attend to each
other (one layer, masked to the frame) and give the frame's height and focal.
Modality dropout: keypoints or tokens withheld at random (both on 10%), so all four test modes are in distribution.
"""
from __future__ import annotations

import math
import os
import pickle
import sys
import time

os.environ.setdefault("XFORMERS_DISABLED", "1")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

DEV = "cuda"
S, R, G, NK, DT, D = 256, 224, 16, 49, 384, 256
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)


# ---------------------------------------------------------------- caches
@torch.no_grad()
def cache(sd: str, clip_dir: str, ckpt: str) -> None:
    import dino_compat
    x = np.load(f"{sd}/crops224.npy", mmap_mode="r"); n = len(x)
    if not os.path.exists(f"{sd}/proto_tok.npy"):
        m = dino_compat.load(ckpt, DEV)
        tok = np.lib.format.open_memmap(f"{sd}/proto_tok.npy", mode="w+", dtype=np.float16, shape=(n, G * G, DT))
        glob_ = np.zeros((n, 5, DT), np.float16)
        for s in range(0, n, 128):
            b = torch.from_numpy(np.ascontiguousarray(x[s:s + 128][..., ::-1])).to(DEV).permute(0, 3, 1, 2).float() / 255
            b = (F.interpolate(b, size=S, mode="bilinear", align_corners=False) - MEAN) / STD
            with torch.autocast("cuda"):
                o = m.forward_features(b)
            tok[s:s + len(b)] = o["x_norm_patchtokens"].half().cpu().numpy()
            glob_[s:s + len(b)] = torch.cat([o["x_norm_clstoken"][:, None], o["x_norm_regtokens"]], 1).half().cpu().numpy()
            if (s // 128) % 50 == 0:
                print(f"RESULT tokens {s + len(b)}/{n}", flush=True)
        tok.flush(); np.save(f"{sd}/proto_glob.npy", glob_)
    r = np.load(f"{sd}/crops224_reg.npz"); clips = r["clips"]
    kp = np.zeros((n, NK, 2), np.float32); vis = np.zeros((n, NK), bool)
    for c in clips:
        z = np.load(f"{clip_dir}/{c}.npz", allow_pickle=True); rows = np.nonzero(r["clip"] == c)[0]; d = r["det"][rows]
        b = z["box"][d]; cen = np.stack([0.5 * (b[:, 0] + b[:, 2]), 0.5 * (b[:, 1] + b[:, 3])], 1)
        half = 0.5 * 1.25 * np.maximum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1])
        kp[rows] = ((z["kp"][d] - cen[:, None]) / (2 * half[:, None, None]) + 0.5)      # 0..1 across the crop
        vis[rows] = z["agree"][d] > 0.5
    vis &= (kp > 0).all(-1) & (kp < 1).all(-1)
    mk = np.load(f"{sd}/crops224_masks.npy", mmap_mode="r"); c_ = ((np.arange(G) + 0.5) * R / G).astype(int)
    boat = np.zeros((n, G * G), bool)
    for s in range(0, n, 2048):
        bits = np.unpackbits(np.asarray(mk[s:s + 2048]), axis=1)[:, :R * R].reshape(-1, R, R)
        boat[s:s + 2048] = bits[:, c_][:, :, c_].reshape(-1, G * G).astype(bool)
    np.savez(f"{sd}/proto_aux.npz", kp=kp, vis=vis, boat=boat)
    print(f"RESULT caches written: visible keypoints per crop median {np.median(vis.sum(1)):.0f} of {NK}; boat tokens per crop median {np.median(boat.sum(1)):.0f} of {G * G}", flush=True)


# ---------------------------------------------------------------- model
class Proto(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.tok_in = nn.Linear(DT, D); self.tok_pos = nn.Parameter(torch.randn(G * G, D) * 0.02); self.boat_flag = nn.Parameter(torch.zeros(2, D))
        self.kp_id = nn.Parameter(torch.randn(NK, D) * 0.02); self.kp_xy = nn.Sequential(nn.Linear(2, D), nn.GELU(), nn.Linear(D, D)); self.kp_feat = nn.Linear(DT, D)
        self.pos_in = nn.Sequential(nn.Linear(3, D), nn.GELU(), nn.Linear(D, D))
        self.query = nn.Parameter(torch.randn(3, D) * 0.02)                    # frame, pose, boat
        self.give_frame, self.give_pose = nn.Linear(2, D), nn.Linear(3, D)
        self.held = nn.Parameter(torch.zeros(2, D))
        layer = nn.TransformerEncoderLayer(D, 8, 4 * D, 0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, 3)
        self.cross = nn.TransformerEncoderLayer(D, 8, 4 * D, 0.1, batch_first=True, norm_first=True)   # boats of one frame
        self.cross_pos = nn.Linear(D, D)
        self.frame_lone, self.frame_all = nn.Linear(D, 4), nn.Linear(D, 4)
        self.pose_out = nn.Linear(D, 5)                                        # heading dir (2), log kappa, log speed mean, logvar
        self.boat_out = nn.Linear(D, 64)

    def forward(self, tok, kp, vis, boat, pos, fval, fgiven, pval, pgiven, use_kp, use_tok, group):
        b = len(tok)
        t = self.tok_in(tok.float()) + self.tok_pos + self.boat_flag[boat.long()]
        grid = (kp * 2 - 1).view(b, NK, 1, 2)
        samp = F.grid_sample(tok.float().transpose(1, 2).reshape(b, DT, G, G), grid, align_corners=False)[..., 0].transpose(1, 2)
        k = self.kp_id + self.kp_xy(kp) + self.kp_feat(samp)
        q = self.query.expand(b, -1, -1).clone()
        q[:, 0] += fgiven[:, None] * self.give_frame(fval) + (1 - fgiven[:, None]) * self.held[0]
        q[:, 1] += pgiven[:, None] * self.give_pose(pval) + (1 - pgiven[:, None]) * self.held[1]
        seq = torch.cat([q, self.pos_in(pos)[:, None], k, t], 1)
        pad = torch.cat([torch.zeros(b, 4, dtype=torch.bool, device=tok.device), ~(vis & use_kp[:, None]), (~use_tok[:, None]).expand(b, G * G)], 1)
        h = self.enc(seq, src_key_padding_mask=pad)
        fr, po, bo = h[:, 0], h[:, 1], h[:, 2]
        same = group[:, None] == group[None, :]
        fc = self.cross((fr + self.cross_pos(h[:, 3]))[None], src_mask=~same)[0]
        return dict(frame_lone=self.frame_lone(fr), frame_all=self.frame_all(fc), pose=self.pose_out(po), boat=F.normalize(self.boat_out(bo), dim=-1))


def gauss_nll(out: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    d = y.shape[1]; mu, lv = out[:, :d], out[:, d:].clamp(-6, 6)
    return 0.5 * ((y - mu) ** 2 * torch.exp(-lv) + lv).mean(1)


def vm_nll(out: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """von Mises: out[:, :2] mean direction, out[:, 2] log concentration; y unit (sideways, away)."""
    mu = F.normalize(out[:, :2], dim=1); kap = torch.exp(out[:, 2].clamp(-3, 5))
    return -kap * (mu * y).sum(1) + torch.log(torch.special.i0e(kap)) + kap


# ---------------------------------------------------------------- data
class Data:
    def __init__(self, sd: str) -> None:
        self.tok = np.load(f"{sd}/proto_tok.npy", mmap_mode="r"); self.glob = np.load(f"{sd}/proto_glob.npy")
        a = np.load(f"{sd}/proto_aux.npz"); self.kp, self.vis, self.boat = a["kp"], a["vis"], a["boat"]
        L = np.load(f"{sd}/crops224_labels.npz"); r = np.load(f"{sd}/crops224_reg.npz"); sp = np.load(f"{sd}/split_v2.npz")
        self.track, self.group = L["track"], L["group"]; self.clip = r["clip"]; self.sample = r["sample"]
        self.frame_ok, self.head_ok, self.speed_ok = L["frame_ok"], L["head_ok"], L["speed_ok"]
        self.head = L["head"].astype(np.float32)
        tr = sp["train"]; f = np.stack([np.log(r["cam_h"]), np.log(r["focal"])], 1).astype(np.float32)
        ok = np.zeros(len(f), bool); ok[tr] = True
        self.fm, self.fs = f[ok & self.frame_ok].mean(0), f[ok & self.frame_ok].std(0)
        self.frame = (f - self.fm) / self.fs
        ls = np.log(np.maximum(L["speed"], 0.2)).astype(np.float32); self.sm, self.ss = ls[ok & self.speed_ok].mean(), ls[ok & self.speed_ok].std()
        self.lspeed = (ls - self.sm) / self.ss
        p = r["pos"].astype(np.float32); self.pm, self.ps = p[tr].mean(0), p[tr].std(0); self.pos = (p - self.pm) / self.ps
        self.train, self.test = tr, sp["test"]
        self.groups = {}
        for i in range(len(self.group)):
            self.groups.setdefault(int(self.group[i]), []).append(i)
        self.by_clip = {}
        for g, idx in self.groups.items():
            self.by_clip.setdefault(self.clip[idx[0]], []).append((int(self.sample[idx[0]]), g))
        for c in self.by_clip:
            self.by_clip[c].sort()
        tset = set(tr.tolist()); self.train_groups = [g for g, idx in self.groups.items() if idx[0] in tset]
        self.test_groups = [g for g, idx in self.groups.items() if idx[0] in set(self.test.tolist())]

    def pair(self, rng: np.random.Generator, groups: list[int]) -> tuple[list[int], list[int]]:
        g = groups[rng.integers(len(groups))]; lst = self.by_clip[self.clip[self.groups[g][0]]]
        p = [q for q, (_, gg) in enumerate(lst) if gg == g][0]; p2 = int(np.clip(p + rng.choice([-15, -12, -9, -6, -3, 3, 6, 9, 12, 15]), 0, len(lst) - 1))   # 2.4-12 s apart: position alone can't tell boats apart
        if p2 == p:
            p2 = min(p + 1, len(lst) - 1) if p + 1 < len(lst) else max(p - 1, 0)
        return self.groups[g][:10], self.groups[lst[p2][1]][:10]

    def batch(self, idx: np.ndarray) -> dict[str, torch.Tensor]:
        o = np.argsort(idx); inv = np.argsort(o); srt = idx[o]
        t = torch.from_numpy(np.asarray(self.tok[srt])[inv])
        cv = lambda a, dt=torch.float32: torch.from_numpy(np.asarray(a[idx])).to(DEV, dt)
        return dict(tok=t.to(DEV), kp=cv(self.kp), vis=cv(self.vis, torch.bool), boat=cv(self.boat, torch.bool), pos=cv(self.pos),
                    frame=cv(self.frame), frame_ok=cv(self.frame_ok, torch.bool), head=cv(self.head), head_ok=cv(self.head_ok, torch.bool),
                    lspeed=cv(self.lspeed), speed_ok=cv(self.speed_ok, torch.bool), track=cv(self.track, torch.long), group=cv(self.group, torch.long))


def run(net: Proto, bt: dict, rng: np.random.Generator | None, mode: str = "train", frame_shift: float = 0.0, pose_given: bool = False) -> dict:
    b = len(bt["tok"]); dev = bt["tok"].device
    if rng is not None:                                             # training: random givens and modality dropout
        gs = torch.unique(bt["group"]); fg_g = (torch.rand(len(gs), device=dev) < 0.5)
        fgiven = fg_g[torch.searchsorted(gs, bt["group"])].float() * bt["frame_ok"].float()
        pgiven = (torch.rand(b, device=dev) < 0.5).float() * bt["head_ok"].float()
        u = torch.rand(b, device=dev); use_kp = ~((u < 0.25) | (u > 0.9)); use_tok = ~((u >= 0.25) & (u < 0.5) | (u > 0.9))
    else:
        fgiven = torch.full((b,), 1.0 if frame_shift else 0.0, device=dev); pgiven = bt["head_ok"].float() if pose_given else torch.zeros(b, device=dev)
        use_kp = torch.full((b,), mode in ("both", "kp"), dtype=torch.bool, device=dev); use_tok = torch.full((b,), mode in ("both", "tok"), dtype=torch.bool, device=dev)
    fval = bt["frame"].clone(); fval[:, 0] += frame_shift
    pval = torch.cat([bt["head"], bt["lspeed"][:, None]], 1)
    return dict(out=net(bt["tok"], bt["kp"], bt["vis"], bt["boat"], bt["pos"], fval, fgiven, pval, pgiven, use_kp, use_tok, bt["group"]), fgiven=fgiven, pgiven=pgiven)


def losses(o: dict, bt: dict, na: int) -> tuple[torch.Tensor, dict]:
    out = o["out"]; hf = (1 - o["fgiven"]) * bt["frame_ok"].float(); hp = (1 - o["pgiven"])
    w = lambda v, m: (v * m).sum() / m.sum().clamp_min(1)
    lf = w(gauss_nll(out["frame_lone"], bt["frame"]), hf) + w(gauss_nll(out["frame_all"], bt["frame"]), hf)
    lh = w(vm_nll(out["pose"][:, :3], bt["head"]), hp * bt["head_ok"].float())
    ls = w(gauss_nll(out["pose"][:, 3:5], bt["lspeed"][:, None]), hp * bt["speed_ok"].float())
    e = out["boat"]; ea, eb = e[:na], e[na:]; ta, tb = bt["track"][:na], bt["track"][na:]
    pos = ta[:, None] == tb[None, :]; has = pos.any(1)
    lg = (ea @ eb.T) / 0.1; lb = (torch.logsumexp(lg, 1) - torch.logsumexp(lg.masked_fill(~pos, -1e4), 1))[has].mean()
    pos2 = pos.T; has2 = pos2.any(1); lg2 = lg.T; lb = 0.5 * (lb + (torch.logsumexp(lg2, 1) - torch.logsumexp(lg2.masked_fill(~pos2, -1e4), 1))[has2].mean())
    return lf + lh + ls + 0.5 * lb, dict(frame=float(lf), heading=float(lh), speed=float(ls), boat=float(lb))


def make_batch(d: Data, rng: np.random.Generator, groups: list[int], pairs: int = 8) -> tuple[dict, int]:
    A, B = [], []
    for _ in range(pairs):
        a, b = d.pair(rng, groups); A += a; B += b
    return d.batch(np.array(A + B)), len(A)


# ---------------------------------------------------------------- scoring
@torch.no_grad()
def score(net: Proto, d: Data, tag: str) -> None:
    net.eval(); rng = np.random.default_rng(1)
    pairs = [d.pair(rng, d.test_groups) for _ in range(600)]
    for mode in ("both", "kp", "tok", "geom"):
        acc = {k: [] for k in ("fl", "fa", "fsd", "fasd", "fy", "fok", "h", "k", "hy", "hok", "s", "ssd", "sy", "sok", "hit", "chance")}
        for i in range(0, len(pairs), 8):
            A = sum([p[0] for p in pairs[i:i + 8]], []); B = sum([p[1] for p in pairs[i:i + 8]], [])
            bt = d.batch(np.array(A + B)); o = run(net, bt, None, mode)["out"]; na = len(A)
            acc["fl"].append(o["frame_lone"][:, :2].cpu()); acc["fsd"].append(torch.exp(0.5 * o["frame_lone"][:, 2:].clamp(-6, 6)).cpu())
            acc["fa"].append(o["frame_all"][:, :2].cpu()); acc["fasd"].append(torch.exp(0.5 * o["frame_all"][:, 2:].clamp(-6, 6)).cpu())
            acc["fy"].append(bt["frame"].cpu()); acc["fok"].append(bt["frame_ok"].cpu())
            acc["h"].append(F.normalize(o["pose"][:, :2], dim=1).cpu()); acc["k"].append(o["pose"][:, 2].cpu()); acc["hy"].append(bt["head"].cpu()); acc["hok"].append(bt["head_ok"].cpu())
            acc["s"].append(o["pose"][:, 3].cpu()); acc["ssd"].append(torch.exp(0.5 * o["pose"][:, 4].clamp(-6, 6)).cpu()); acc["sy"].append(bt["lspeed"].cpu()); acc["sok"].append(bt["speed_ok"].cpu())
            e = o["boat"]; ta, tb = bt["track"][:na], bt["track"][na:]
            # boat pick within each pair: crop in frame A -> nearest crop in its partner frame B (candidates: that frame's boats)
            off_a = off_b = 0
            for p in pairs[i:i + 8]:
                la, lb = len(p[0]), len(p[1])
                sim = e[off_a:off_a + la] @ e[na + off_b:na + off_b + lb].T
                tA, tB = ta[off_a:off_a + la], tb[off_b:off_b + lb]
                for q in range(la):
                    if (tB == tA[q]).any() and lb > 1:
                        acc["hit"].append(float(tB[sim[q].argmax()] == tA[q])); acc["chance"].append(1 / lb)
                off_a += la; off_b += lb
        cat = {k: (torch.cat(v).numpy() if v and torch.is_tensor(v[0]) else np.array(v)) for k, v in acc.items()}
        fok, hok, sok = cat["fok"], cat["hok"], cat["sok"]
        line = f"RESULT {tag} [{mode:4s}]"
        for nm, q in (("height", 0), ("focal", 1)):
            for lab, k_, sk in (("alone", "fl", "fsd"), ("with other boats", "fa", "fasd")):
                err = np.abs(cat[k_][fok, q] - cat["fy"][fok, q]); triv = np.abs(cat["fy"][fok, q])   # 0 = training mean
                pct = lambda e_: 100 * (np.exp(np.median(e_) * d.fs[q]) - 1)
                rho = spearmanr(cat[sk][fok, q], err).correlation; cov = np.mean(err <= cat[sk][fok, q])
                print(f"{line} {nm} {lab}: median error {pct(err):.0f}% (guess the average {pct(triv):.0f}%), confidence-error corr {rho:+.2f}, 68% interval covers {cov:.0%}", flush=True)
        hd = np.degrees(np.arccos(np.clip((cat["h"][hok] * cat["hy"][hok]).sum(1), -1, 1))); kp_ = cat["k"][hok]
        conf = kp_ >= np.median(kp_)
        print(f"{line} heading: median error {np.median(hd):.0f} deg, within 45 deg {np.mean(hd < 45):.0%}, wrong way {np.mean(hd > 135):.0%}; most confident half {np.median(hd[conf]):.0f} deg vs least {np.median(hd[~conf]):.0f}; confidence-error corr {spearmanr(-kp_, hd).correlation:+.2f}", flush=True)
        se = np.abs(cat["s"][sok] - cat["sy"][sok]) * d.ss; st = np.abs(cat["sy"][sok]) * d.ss
        print(f"{line} speed: median error {100 * (np.exp(np.median(se)) - 1):.0f}% (guess the average {100 * (np.exp(np.median(st)) - 1):.0f}%), confidence-error corr {spearmanr(cat['ssd'][sok], se).correlation:+.2f}", flush=True)
        print(f"{line} boat identity: picks the same boat in a nearby frame {np.mean(cat['hit']):.0%} of {len(cat['hit'])} (chance {np.mean(cat['chance']):.0%})", flush=True)
    # causal: does a wrong given height move the frame and pose outputs?
    bt = d.batch(np.array(sum([p[0] for p in pairs[:40]], [])))
    base = run(net, bt, None, "both", frame_shift=1e-9)["out"]; up = run(net, bt, None, "both", frame_shift=float(np.log(1.3) / d.fs[0]))["out"]
    df = float((up["frame_all"][:, 1] - base["frame_all"][:, 1]).mean() * d.fs[1]); ds = float((up["pose"][:, 3] - base["pose"][:, 3]).mean() * d.ss)
    dh = float(np.degrees(np.arccos(np.clip((F.normalize(up["pose"][:, :2], dim=1) * F.normalize(base["pose"][:, :2], dim=1)).sum(1).cpu().numpy(), -1, 1))).mean())
    print(f"RESULT {tag} causal: giving a height 30% too high moves the frame's focal estimate by {100 * (np.exp(df) - 1):+.0f}%, speed by {100 * (np.exp(ds) - 1):+.0f}%, heading by {dh:.1f} deg", flush=True)
    net.train()


def linear_baseline(d: Data) -> None:
    """Heading from the frozen summary + register tokens alone (ridge), same split: the bar the prototype must beat."""
    tr = d.train[d.head_ok[d.train]]; te = d.test[d.head_ok[d.test]]
    x = d.glob.reshape(len(d.glob), -1).astype(np.float32); mu, sd = x[tr].mean(0), x[tr].std(0) + 1e-6
    a = (x[tr] - mu) / sd; b = (x[te] - mu) / sd
    w = np.linalg.solve(a.T @ a + 10 * len(a) / 1000 * np.eye(a.shape[1]), a.T @ d.head[tr]); pr = b @ w
    err = np.degrees(np.arccos(np.clip((pr / np.linalg.norm(pr, axis=1, keepdims=True) * d.head[te]).sum(1), -1, 1)))
    print(f"RESULT baseline linear readout of the frozen summary tokens: heading median {np.median(err):.0f} deg, within 45 deg {np.mean(err < 45):.0%}, wrong way {np.mean(err > 135):.0%} ({len(te)} test crops)", flush=True)


def train(sd: str, out: str, steps: int) -> None:
    torch.manual_seed(0); rng = np.random.default_rng(0)
    d = Data(sd); linear_baseline(d)
    print(f"RESULT train {len(d.train)} crops in {len(d.train_groups)} frames; test {len(d.test)} crops in {len(d.test_groups)} frames", flush=True)
    net = Proto().to(DEV); opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=steps, pct_start=0.05); t0 = time.time()
    for step in range(steps):
        bt, na = make_batch(d, rng, d.train_groups)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = run(net, bt, rng)
        loss, st = losses({**o, "out": {k: v.float() for k, v in o["out"].items()}}, bt, na)
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        if step % 500 == 0:
            print(f"RESULT step {step}: loss {float(loss):.3f}  " + "  ".join(f"{k} {v:.3f}" for k, v in st.items()) + f"  {time.time() - t0:.0f}s", flush=True)
        if (step + 1) % 4000 == 0 or step + 1 == steps:
            torch.save(dict(state=net.state_dict(), step=step + 1, norm=dict(fm=d.fm, fs=d.fs, sm=d.sm, ss=d.ss, pm=d.pm, ps=d.ps)), out)
            score(net, d, f"step {step + 1}")


if __name__ == "__main__":
    if sys.argv[1] == "cache":
        cache(*sys.argv[2:5])
    else:
        train(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 12000)
