"""Synthetic overlap for training: paste another boat next to / over the tracked boat (label-free).

paste_boats(x, boat_tok, perm, ...) takes a batch of normalised views x (B, 3, H, W) and their tracked-boat token masks
(B, g*g), cuts the tracked boat out of view perm[b] (token mask upsampled, edges feathered), moves it sideways by a
random 30-70 % of the view and a little up or down, and lays it over view b. Returns the composite views and, per
token of view b, how much of it the pasted boat now covers. The trainer then asks the student's tokens on the composite
to match the teacher's tokens on the CLEAN view wherever the tracked boat is still visible: a neighbouring boat must
not change a boat's codes.
"""
import torch
import torch.nn.functional as F


def feather(mask: torch.Tensor, sigma: float = 3.0) -> torch.Tensor:
    """(B, 1, H, W) 0/1 mask -> soft edges (Gaussian blur), values in 0..1."""
    r = int(3*sigma); k = torch.exp(-(torch.arange(-r, r + 1, device=mask.device, dtype=mask.dtype)**2)/(2*sigma*sigma)); k = k/k.sum()
    m = F.conv2d(F.pad(mask, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1)); return F.conv2d(F.pad(m, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1)).clamp(0, 1)


def translate(img: torch.Tensor, dx: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
    """Shift (B, C, H, W) by (dx, dy) pixels per item (positive = right / down), zeros where nothing comes in."""
    B, _, H, W = img.shape; theta = torch.zeros(B, 2, 3, device=img.device, dtype=img.dtype); theta[:, 0, 0] = 1; theta[:, 1, 1] = 1
    theta[:, 0, 2] = -2*dx/W; theta[:, 1, 2] = -2*dy/H
    return F.grid_sample(img, F.affine_grid(theta, img.shape, align_corners=False), mode="bilinear", padding_mode="zeros", align_corners=False)


def paste_boats(x: torch.Tensor, boat_tok: torch.Tensor, perm: torch.Tensor, g: int, gen: torch.Generator | None = None,
                lo: float = 0.3, hi: float = 0.7, dy_max: float = 0.1, sigma: float = 3.0) -> tuple:
    """x (B, 3, H, W) views, boat_tok (B, g*g) bool tracked-boat token masks, perm (B,) source view for each target.
    Returns (composite (B, 3, H, W), cover (B, g*g) = share of each target token covered by the pasted boat)."""
    B, _, H, W = x.shape; src = x[perm]; m = boat_tok[perm].float().view(B, 1, g, g)
    m = feather(F.interpolate(m, size=(H, W), mode="nearest"), sigma)
    side = torch.where(torch.rand(B, generator=gen, device="cpu") < 0.5, -1.0, 1.0).to(x.device)
    dx = side*(lo + (hi - lo)*torch.rand(B, generator=gen, device="cpu").to(x.device))*W; dy = (torch.rand(B, generator=gen, device="cpu").to(x.device)*2 - 1)*dy_max*H
    ms = translate(m, dx, dy); xs = translate(src, dx, dy); comp = x*(1 - ms) + xs*ms
    return comp, F.avg_pool2d(ms, H//g).flatten(1)


def paste_loss(student_tok: torch.Tensor, clean_tok: torch.Tensor, boat_tok: torch.Tensor, cover: torch.Tensor, max_cover: float = 0.25) -> tuple:
    """1 - cosine between the student's tokens on the composite and the (detached) clean tokens, over the target's
    tracked-boat tokens that the paste covers by at most max_cover. Returns (loss, mean cosine, tokens used)."""
    keep = boat_tok & (cover <= max_cover)
    if not keep.any(): return student_tok.sum()*0, 1.0, 0
    cos = (F.normalize(student_tok.float(), dim=-1)*F.normalize(clean_tok.float().detach(), dim=-1)).sum(-1)[keep]
    return (1 - cos).mean(), float(cos.mean()), int(keep.sum())
