"""Push-apart terms for the dense embedding (label-free).

seen_apart_loss   Two patches that sit next to each other in THIS view but whose flow-matched partners in ANOTHER frame
                  of the same boat are far apart are different points on the boat. Their codes here must be at least as
                  different as a FIXED reference model's codes of the two partners there.
                  The reference must be frozen (the stock model). Run 1 used the EMA teacher minus a margin: the
                  student moved, the teacher followed, the target dropped again, and in 1000 steps every code was
                  pushed toward orthogonal noise (neighbour cosine 0.90 -> 0.46, alignment 0.72 -> 0.69).
local_structure_loss   Two neighbouring patches that the frozen stock model tells apart must stay at least that far apart
                  in the student. Unlike an anchor through an adapter, this cannot be absorbed by a linear map: it
                  constrains similarities BETWEEN the student's own tokens.
Both act on backbone tokens, are hinges (they never pull codes together), and return (loss, share of pairs active).
"""
import torch
import torch.nn.functional as F

OFFSETS = ((0, 1), (1, 0), (1, 1), (1, -1), (0, 2), (2, 0))


def neighbour_pairs(g: int, offsets: tuple = OFFSETS, device: str = "cpu") -> tuple:
    """Index pairs (i, j) of tokens on a g x g grid separated by each offset (dy, dx), row-major indices."""
    yy, xx = torch.meshgrid(torch.arange(g), torch.arange(g), indexing="ij"); ii, jj = [], []
    for dy, dx in offsets:
        ok = (yy + dy < g) & (xx + dx >= 0) & (xx + dx < g)
        ii.append((yy*g + xx)[ok]); jj.append(((yy + dy)*g + xx + dx)[ok])
    return torch.cat(ii).to(device), torch.cat(jj).to(device)


def seen_apart_loss(zs: torch.Tensor, zt: torch.Tensor, mt: torch.Tensor, g: int, pairs: tuple, far: float = 5.0,
                    margin: float = 0.0, keep: torch.Tensor | None = None) -> tuple:
    """zs (B,T,D) student tokens of view a; zt (B,T,D) teacher tokens of view b; mt (B,T) index into view b or -1;
    keep (B,T) bool = student tokens to use (unmasked)."""
    i, j = pairs; zs = F.normalize(zs.float(), dim=-1); zt = F.normalize(zt.float(), dim=-1)
    mi, mj = mt[:, i], mt[:, j]; ok = (mi >= 0) & (mj >= 0)
    if keep is not None: ok = ok & keep[:, i] & keep[:, j]
    ci, cj = mi.clamp(min=0), mj.clamp(min=0)
    d = torch.hypot((ci//g - cj//g).float(), (ci % g - cj % g).float()); ok = ok & (d >= far)
    if not ok.any(): return zs.sum()*0, 0.0
    cos_s = (zs[:, i]*zs[:, j]).sum(-1)
    ti = torch.gather(zt, 1, ci[..., None].expand(-1, -1, zt.shape[-1])); tj = torch.gather(zt, 1, cj[..., None].expand(-1, -1, zt.shape[-1]))
    viol = F.relu(cos_s - ((ti*tj).sum(-1) - margin))[ok]
    return viol.mean(), float((viol > 0).float().mean())


def local_structure_loss(zs: torch.Tensor, zstock: torch.Tensor, pairs: tuple, margin: float = 0.0,
                         keep: torch.Tensor | None = None) -> tuple:
    """zs (B,T,D) student tokens, zstock (B,T,D) frozen stock tokens of the SAME view."""
    i, j = pairs; zs = F.normalize(zs.float(), dim=-1); zk = F.normalize(zstock.float(), dim=-1)
    viol = F.relu((zs[:, i]*zs[:, j]).sum(-1) - ((zk[:, i]*zk[:, j]).sum(-1) + margin))
    if keep is not None:
        ok = keep[:, i] & keep[:, j]
        if not ok.any(): return zs.sum()*0, 0.0
        viol = viol[ok]
    return viol.mean(), float((viol > 0).float().mean())


NEAR_OFFSETS = ((0, 1), (1, 0), (1, 1), (1, -1))


def track_metric_loss(zs: torch.Tensor, mt: torch.Tensor, ra: torch.Tensor, rb: torch.Tensor, g: int, near_pairs: tuple, keep: torch.Tensor | None = None,
                      shrink: float = 0.5, gain: float = 1.0, reach: float = 10.0, prior: float = 0.0, n_pairs: int = 2048) -> tuple:
    """Warp the token space around the boat, but only along differences a FROZEN model shows in both frames (label-free).

    zs (B,T,D) student tokens of view a; mt (B,T) flow-matched token index in view b (another frame of the boat) or -1;
    ra, rb (B,T,D) frozen reference tokens of views a and b.
    For a pair (i, j) with partners (i', j'): r_hi / r_lo = larger / smaller of the frozen cosines cos(ra_i, ra_j), cos(rb_i', rb_j').
    1 - r_hi is the separation the frozen tokens show in BOTH frames ("consistently separable").
    PUSH  random matched pairs seen >= 2 tokens apart: student cosine <= 1 - (1 - r_hi) * (1 + gain * min(d, reach) / reach), d = larger
          separation over the two frames. Nothing is pushed unless the frozen tokens separate the pair in both frames; the further apart
          the pair has been seen, the more that separation is amplified. Image position alone cannot earn a push.
    PULL  neighbours here whose partners are neighbours there: student cosine >= 1 - shrink * (1 - r_lo) (their frozen separation, shrunk).
    PRIOR (weight prior, weak) random pairs of ALL tokens keep the frozen model's cosine: (cos_student - cos_frozen)^2.
    Every target comes from the frozen model, so the codes cannot ratchet into noise.
    Returns (pull, push, prior, share of pull pairs active, share of push pairs active)."""
    zs = F.normalize(zs.float(), dim=-1); ra = F.normalize(ra.float(), dim=-1); rb = F.normalize(rb.float(), dim=-1); ok_t = mt >= 0
    if keep is not None: ok_t = ok_t & keep
    def cos(z, i, j): return (z.gather(1, i[..., None].expand(-1, -1, z.shape[-1]))*z.gather(1, j[..., None].expand(-1, -1, z.shape[-1]))).sum(-1)
    def both(i, j):                                                         # larger separation over the two frames, frozen cosines hi / lo
        ci, cj = mt.gather(1, i).clamp(min=0), mt.gather(1, j).clamp(min=0)
        da = torch.hypot((i//g - j//g).float(), (i % g - j % g).float()); db = torch.hypot((ci//g - cj//g).float(), (ci % g - cj % g).float())
        c1, c2 = cos(ra, i, j), cos(rb, ci, cj); return torch.maximum(da, db), torch.maximum(c1, c2), torch.minimum(c1, c2)
    B, T = mt.shape; zero = zs.sum()*0; ni, nj = near_pairs; ni = ni[None].expand(B, -1); nj = nj[None].expand(B, -1)
    d, _, r_lo = both(ni, nj); okn = ok_t.gather(1, ni) & ok_t.gather(1, nj) & (d <= 1.5)
    if okn.any(): v = F.relu(1 - shrink*(1 - r_lo) - cos(zs, ni, nj))[okn]; l_pull, a_pull = v.mean(), float((v > 0).float().mean())
    else: l_pull, a_pull = zero, 0.0
    w = ok_t.float() + 1e-8; ri = torch.multinomial(w, n_pairs, replacement=True); rj = torch.multinomial(w, n_pairs, replacement=True)
    d, r_hi, _ = both(ri, rj); okr = ok_t.gather(1, ri) & ok_t.gather(1, rj) & (d >= 2.0)
    if okr.any(): v = F.relu(cos(zs, ri, rj) - (1 - (1 - r_hi)*(1 + gain*d.clamp(max=reach)/reach)))[okr]; l_push, a_push = v.mean(), float((v > 0).float().mean())
    else: l_push, a_push = zero, 0.0
    l_prior = zero
    if prior > 0:
        pi = torch.randint(0, T, (B, n_pairs), device=zs.device); pj = torch.randint(0, T, (B, n_pairs), device=zs.device); l_prior = ((cos(zs, pi, pj) - cos(ra, pi, pj))**2).mean()
    return l_pull, l_push, l_prior, a_pull, a_push
