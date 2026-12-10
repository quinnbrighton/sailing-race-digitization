"""Matching targets at half-patch (3.5 px of the crop) resolution, with the student still making ONE pass per view.

The student's tokens stay on the 32 x 32 grid (7 px patches). The TEACHER is run four times per view at half-patch
shifts and the passes are interleaved into a 64 x 64 grid. Each student token must then pick its partner out of
4,096 teacher tokens spaced 3.5 px apart, not 1,024 spaced 7 px apart: the partner is located twice as precisely, and
the wrong answers include the partner's own half-patch neighbours, so codes have to change within a patch.

Fine-grid convention (shared with kinds.interleave): fine token (fy, fx) is the 14 px patch whose top-left pixel in
the 448 view is (7 fy, 7 fx), so it is CENTRED at pixel (7 (fy + 1), 7 (fx + 1)). Coarse token (y, x) = fine (2y, 2x).
"""
import numpy as np
import torch
import torch.nn.functional as F

SHIFTS = ((0, 0), (0, 1), (1, 0), (1, 1))          # (dy, dx) in half patches, the order interleave_batch expects


def shift_view(x: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
    """(B,3,H,W) moved up/left by (dy, dx) pixels, edge replicated, same size."""
    return x if dy == 0 and dx == 0 else F.pad(x[:, :, dy:, dx:], (0, dx, 0, dy), mode="replicate")


def interleave_batch(parts: list, g: int) -> torch.Tensor:
    """Four (B, g*g, D) token grids in SHIFTS order -> (B, 2g*2g, D), row-major on the fine grid."""
    B, _, D = parts[0].shape; out = parts[0].new_zeros(B, 2*g, 2*g, D)
    for p, (dy, dx) in zip(parts, SHIFTS): out[:, dy::2, dx::2] = p.view(B, g, g, D)
    return out.view(B, 4*g*g, D)


@torch.no_grad()
def fine_tokens(model: torch.nn.Module, x: torch.Tensor, base: torch.Tensor, g: int, patch: int = 14) -> torch.Tensor:
    """Dense teacher tokens (B, 4 g*g, D) of views x. `base` = the unshifted pass's patch tokens (already computed)."""
    h = patch//2
    return interleave_batch([base] + [model.forward_features(shift_view(x, dy*h, dx*h))["x_norm_patchtokens"] for dy, dx in SHIFTS[1:]], g)


def fine_index(u: np.ndarray, v: np.ndarray, g: int, patch: int = 14) -> tuple:
    """Fine token whose centre is nearest to view pixel (u, v). Returns (index into the 2g x 2g grid, valid)."""
    h = patch/2; fx = np.floor(u/h - 0.5).astype(int); fy = np.floor(v/h - 0.5).astype(int)
    return fy*2*g + fx, (fx >= 0) & (fx < 2*g) & (fy >= 0) & (fy < 2*g)


def pack(fine: np.ndarray, coarse: np.ndarray, g: int) -> np.ndarray:
    """One int64 per token carrying both the fine and the coarse partner (the loader returns a single array)."""
    return fine.astype(np.int64)*(g*g) + coarse.astype(np.int64)


def unpack(mt: torch.Tensor, g: int) -> tuple:
    """(fine, coarse) partner indices from a packed (B,T) tensor; -1 stays -1 in both."""
    ok = mt >= 0; neg = torch.full_like(mt, -1)
    return torch.where(ok, mt//(g*g), neg), torch.where(ok, mt % (g*g), neg)
