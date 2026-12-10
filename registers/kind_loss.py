"""Kind-aware terms for the dense embedding (label-free): every patch gets a code, crew and water included.

The KIND of a patch (sailcloth, numerals, hull side, deck, crew, water touching the hull, ..., open water) comes from
the FROZEN stock model through kinds.npz (learn_mask.py + kinds.py): a fixed target, so nothing can ratchet.
kind_ce_loss        A linear head on the student's tokens must name each patch's kind. This makes kinds linearly
                    readable from the student, so the crew gets a code of its own without being tied to a spot on the
                    boat, and water is a code, not a hole. Classes are weighted by inverse frequency in the batch.
water_offset_loss   A linear head on the student's WATER tokens must say where the patch sits relative to the boat in
                    this view: offset from the foreground centroid in units of boat size (sqrt of foreground area).
                    Views are random crops, so this is position relative to the boat, not position in the picture.
Both return (loss, a diagnostic).
"""
import torch
import torch.nn.functional as F


def kinds_of(stock_tokens: torch.Tensor, w: torch.Tensor, b: torch.Tensor, C: torch.Tensor, thr: float = 0.5) -> torch.Tensor:
    """(B,T) long kind per token from stock tokens (B,T,D): 0..K-1 = nearest foreground centre, K = open water."""
    z = F.normalize(stock_tokens.float(), dim=-1); k = (z @ C.T).argmax(-1)
    k[torch.sigmoid(z @ w + b) <= thr] = len(C)
    return k


def kinds_token(stock_tokens: torch.Tensor, C: torch.Tensor, mask_tokens: torch.Tensor, water_dir: torch.Tensor, thr: float = 0.7) -> torch.Tensor:
    """Kinds with the boat/water boundary drawn by a FROZEN fine-tuned model's own codes: a token is open water when
    the cosine of that model's token to its water code is >= thr; otherwise its kind is the nearest foreground centre
    of the stock tokens. The mask model must be frozen: a boundary taken from the model being trained can creep.
    stock_tokens, mask_tokens (B,T,D); water_dir (D,) unit. Returns (B,T) long; len(C) = open water."""
    k = (F.normalize(stock_tokens.float(), dim=-1) @ C.T).argmax(-1)
    k[(F.normalize(mask_tokens.float(), dim=-1) @ water_dir.float()) >= thr] = len(C)
    return k


def kind_ce_loss(zs: torch.Tensor, kinds: torch.Tensor, head: torch.nn.Module, n_kinds: int, keep: torch.Tensor | None = None) -> tuple:
    """zs (B,T,D) student tokens, kinds (B,T) in 0..n_kinds-1, keep (B,T) bool. Returns (loss, accuracy)."""
    logits = head(zs.float()); ok = torch.ones_like(kinds, dtype=torch.bool) if keep is None else keep
    lg, kd = logits[ok], kinds[ok]
    if len(kd) == 0: return zs.sum()*0, 0.0
    cnt = torch.bincount(kd, minlength=n_kinds).float(); wt = torch.where(cnt > 0, cnt.sum()/(cnt.clamp(min=1)*(cnt > 0).sum()), torch.zeros_like(cnt))
    return F.cross_entropy(lg, kd, weight=wt), float((lg.argmax(-1) == kd).float().mean())


def boat_offsets(kinds: torch.Tensor, g: int, water: int, min_fg: int = 8) -> tuple:
    """Offset (dx, dy) of every token from its view's foreground centroid, in units of sqrt(foreground token count).
    Returns (offsets (B,T,2), valid (B,) bool = the view has at least min_fg foreground tokens)."""
    idx = torch.arange(g*g, device=kinds.device); xy = torch.stack([(idx % g).float(), (idx//g).float()], -1)       # (T,2)
    fg = (kinds != water).float(); n = fg.sum(1); cen = (fg[..., None]*xy).sum(1)/n.clamp(min=1)[:, None]
    return (xy[None] - cen[:, None])/n.clamp(min=1).sqrt()[:, None, None], n >= min_fg


def water_offset_loss(zs: torch.Tensor, kinds: torch.Tensor, head: torch.nn.Module, g: int, water: int, keep: torch.Tensor | None = None) -> tuple:
    """Smooth-L1 between head(zs) and the boat-relative offset, on open-water tokens only. Returns (loss, mean abs error)."""
    off, valid = boat_offsets(kinds, g, water); ok = (kinds == water) & valid[:, None]
    if keep is not None: ok = ok & keep
    if not ok.any(): return zs.sum()*0, 0.0
    pred = head(zs.float())[ok]; tgt = off[ok]
    return F.smooth_l1_loss(pred, tgt), float((pred - tgt).abs().mean())


def null_loss(zs: torch.Tensor, kinds: torch.Tensor, water: int, null_dir: torch.Tensor | None, pairs: tuple,
              keep: torch.Tensor | None = None, tight: float = 0.9, nb: float = 0.95) -> tuple:
    """Open water goes to ONE code. Every open-water token must have cosine >= `tight` with the null direction
    (null_dir, a slow running mean kept by the trainer; this batch's own detached water mean when None), and two
    neighbouring open-water tokens must have cosine >= `nb`. Hinges that only pull, on water tokens only: boat tokens
    get no gradient from this term. Returns (loss, mean neighbour cosine among water, this batch's water mean direction or None)."""
    z = F.normalize(zs.float(), dim=-1); wm = kinds == water
    if keep is not None: wm = wm & keep
    if not wm.any(): return zs.sum()*0, 0.0, None
    zw = z[wm]; mean = F.normalize(zw.detach().mean(0), dim=0); tgt = mean if null_dir is None else null_dir
    loss = F.relu(tight - zw @ tgt).mean(); i, j = pairs; ok = wm[:, i] & wm[:, j]; nbc = 0.0
    if ok.any(): cos = (z[:, i]*z[:, j]).sum(-1)[ok]; loss = loss + F.relu(nb - cos).mean(); nbc = float(cos.mean())
    return loss, nbc, mean
