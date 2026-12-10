"""Horizon variant (not used in v7; kept for the camera solve) = v6 (reg_proto6.py, unchanged) with a reworked frame register.

  python reg_proto7_horizon.py SET_DIR CLIP_DIR OUT_PREFIX [STEPS]

Why: in v6 the free-form height output stayed worse than guessing the average, and cam_ident.py showed a learned camera
model memorises the ~38 training flights. But one image ratio gives height almost exactly once the horizon is known:
log height ~ log((waterline row - horizon row) / mast length in pixels)   (correlation 0.97 with the solve).
So the frame register now predicts the HORIZON ROW (cross-boat attention, mean + log-variance) and height is COMPUTED:
the ratio averaged over the frame's boats (luff-measured boats weighted 1, box-height fallback 0.3) + one learned
calibration constant + a small bounded correction (|.| <= 0.15). Height errors flow back into the horizon, so the boats'
sizes jointly pin it down. Focal is still predicted freely as in v6. Given frame values now include the horizon.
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

import reg_proto6 as v6
from reg_proto import DEV, gauss_nll
from reg_proto5 import PairSampler
from reg_proto6 import LC, MC, NEST_C, NEST_M, Data6, Proto6, geometry_baseline, mlp


class Data7(Data6):
    def __init__(self, sd: str, clip_dir: str) -> None:
        super().__init__(sd)
        r = np.load(f"{sd}/crops224_reg.npz"); box = np.load(f"{sd}/crops224_labels.npz")["box"]
        y0, cy = np.zeros(len(box)), np.zeros(len(box))
        for c in np.unique(r["clip"]):
            cam = np.load(f"{clip_dir}/{c}_map_camera.npz"); m = r["clip"] == c; y0[m] = cam["y0"][r["sample"][m]]; cy[m] = float(cam["cy"])
        self.hz = ((y0 - cy) / cy).astype(np.float32)                         # horizon row, in half-frame-heights from centre
        self.ywl = ((box[:, 3] - cy) / cy).astype(np.float32)                 # waterline row, same units
        self.luffn = (np.exp(self.scale_raw[:, 1]) / cy).astype(np.float32); self.okl = self.scale_raw[:, 3] > 0
        self.logh = np.log(r["cam_h"]).astype(np.float32)
        ok = self.frame_ok & self.okl
        ratio = np.log(np.maximum(self.ywl - self.hz, 0.02) / self.luffn)
        self.c0 = float(np.median((self.logh - ratio)[np.intersect1d(self.train, np.nonzero(ok)[0])]))

    def batch(self, idx: np.ndarray) -> dict:
        bt = super().batch(idx); cv = lambda a: torch.from_numpy(a[idx]).to(DEV)
        bt.update(hz=cv(self.hz), ywl=cv(self.ywl), luffn=cv(self.luffn), okl=cv(self.okl), logh=cv(self.logh)); return bt


class Proto7(Proto6):
    def __init__(self, mean_tok: torch.Tensor | None = None, c0: float = 0.0) -> None:
        super().__init__(mean_tok)
        self.frame_in = mlp(4)                                                  # given: height, focal, horizon, trusted flag
        self.frame_out = nn.Sequential(nn.LayerNorm(v6.D), nn.Dropout(0.2), nn.Linear(v6.D, 6))  # horizon mu/lv, height corr/lv, focal mu/lv
        self.log_c = nn.Parameter(torch.tensor(float(c0)))


def frame_from_horizon(net: Proto7, raw: torch.Tensor, bt: dict, d: Data7, hz_override: torch.Tensor | None = None) -> dict:
    raw = raw.float(); yh = raw[:, 0] if hz_override is None else hz_override
    lr = torch.log((bt["ywl"] - yh).clamp_min(0.02) / bt["luffn"])
    same = (bt["group"][:, None] == bt["group"][None, :]).float(); wt = same * (0.3 + 0.7 * bt["okl"].float())[None, :]
    logh = (wt @ lr) / wt.sum(1) + net.log_c + 0.15 * torch.tanh(raw[:, 2])
    fm, fs = (torch.tensor(v, device=raw.device, dtype=torch.float32) for v in (d.fm, d.fs))
    compat = torch.stack([(logh - fm[0]) / fs[0], raw[:, 4], raw[:, 3] - 2 * torch.log(fs[0]), raw[:, 5]], 1)   # v6 layout, normalised
    return dict(frame=compat, horizon=raw[:, :2], logh=logh)


def make_forward(d: Data7):
    def forward(net: Proto7, bt: dict, train: bool, mode: str = "both", frame: str = "withheld", kc: int = LC, km: int = MC,
                head_override: torch.Tensor | None = None, z_from: torch.Tensor | None = None, hz_override: torch.Tensor | None = None) -> dict:
        b = len(bt["tok"]); dev = bt["tok"].device
        fval = torch.cat([bt["frame"], bt["hz"][:, None], bt["frame_ok"].float()[:, None]], 1); pval = torch.cat([bt["head"], bt["lspeed"][:, None]], 1)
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
            z = z[z_from]
        pose = e["pose"].float(); hp, sp = F.normalize(pose[:, :2], dim=1), pose[:, 3]
        use_h = (pgiven * bt["head_ok"].float())[:, None]; use_s = pgiven * bt["speed_ok"].float()
        head = use_h * bt["head"] + (1 - use_h) * hp if head_override is None else head_override
        tok_hat, kp_hat = net.decode(z, m, head, use_s * bt["lspeed"] + (1 - use_s) * sp, e["fr"], e["ps"], e["sc"])
        fo = frame_from_horizon(net, e["frame"], bt, d, hz_override)
        return dict(pose=pose, tok=tok_hat.float(), kp=kp_hat.float(), pgiven=pgiven, fgiven=fgiven, **fo)
    return forward


def losses(o: dict, bt: dict, rm: torch.Tensor, base: torch.Tensor) -> tuple[torch.Tensor, dict]:
    loss, st = v6.losses(o, bt, rm, base)                                       # tokens, keypoints, pose, height + focal (via v6 layout)
    m = (1 - o["fgiven"]) * bt["frame_ok"].float()
    l_hz = (gauss_nll(o["horizon"], bt["hz"][:, None]) * m).sum() / m.sum().clamp_min(1)
    st["horizon"] = float(l_hz); return loss + l_hz, st


@torch.no_grad()
def score_horizon(net: Proto7, d: Data7, tag: str) -> None:
    net.eval(); rng = np.random.default_rng(1); fwd = v6.forward
    H, HY, HV, LH, LO, LY, CY = [], [], [], [], [], [], []
    for _ in range(10):
        bt, zf, _ = PairSampler(d, d.test_groups)(rng); ok = bt["frame_ok"]
        o = fwd(net, bt, False, z_from=zf); oo = fwd(net, bt, False, z_from=zf, hz_override=bt["hz"])
        H.append(o["horizon"][ok, 0]); HV.append(o["horizon"][ok, 1]); HY.append(bt["hz"][ok]); LH.append(o["logh"][ok]); LO.append(oo["logh"][ok]); LY.append(bt["logh"][ok])
    H, HV, HY, LH, LO, LY = (torch.cat(v).cpu().numpy() for v in (H, HV, HY, LH, LO, LY))
    cy = 360.0; e = np.abs(H - HY); sd = np.exp(0.5 * np.clip(HV, -8, 8)); avg = np.abs(HY - d.hz[d.train[d.frame_ok[d.train]]].mean())
    print(f"RESULT {tag} horizon register (held out): median error {np.median(e) * cy:.0f} px | guess the average {np.median(avg) * cy:.0f} px; "
          f"confidence-error corr {spearmanr(sd, e).correlation:+.2f}, 68% interval covers {np.mean(e <= sd):.0%}", flush=True)
    pct = lambda v: 100 * (np.exp(np.median(np.abs(v))) - 1)
    print(f"RESULT {tag} height = ratio from the predicted horizon: {pct(LH - LY):.0f}% | same ratio with the TRUE horizon (ceiling) {pct(LO - LY):.0f}%; "
          f"learned calibration {float(net.log_c):+.3f} (start {d.c0:+.3f})", flush=True)
    net.train()


def main() -> None:
    sd, clip_dir, prefix = sys.argv[1:4]; steps = int(sys.argv[4]) if len(sys.argv) > 4 else 6000
    torch.manual_seed(0); rng = np.random.default_rng(0); d = Data7(sd, clip_dir); smp = PairSampler(d, d.train_groups)
    v6.forward = make_forward(d)                                                # v6.score() then scores this model unchanged
    sub = np.sort(rng.choice(d.train, 3000, replace=False)); bt0 = d.batch(sub)
    mean_tok = (bt0["tok"].float() * bt0["boat"][..., None]).sum(0) / bt0["boat"].float().sum(0)[:, None].clamp_min(1); del bt0
    geo, _ = geometry_baseline(d)
    print(f"RESULT train {len(d.train)} crops / {len(smp.clips)} clips; calibration start {d.c0:+.3f}", flush=True)
    net = Proto7(mean_tok, d.c0).to(DEV); ema = copy.deepcopy(net).eval()
    for p in ema.parameters():
        p.requires_grad = False
    opt = torch.optim.AdamW(net.parameters(), 1.5e-4, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1.5e-4, total_steps=steps, pct_start=0.1); t0 = time.time()
    for step in range(steps):
        bt, zf, rm = smp(rng)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = v6.forward(net, bt, True, z_from=zf)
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
            score_horizon(ema, d, f"step {step + 1}"); v6.score(ema, d, f"step {step + 1}", geo); print(f"RESULT saved {path} (averaged weights)", flush=True)


if __name__ == "__main__":
    main()
