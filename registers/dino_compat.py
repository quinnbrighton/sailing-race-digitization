"""One interface for DINOv2 ViT-S/14 and DINOv3 ViT-S/16 so the trainer and the tests run on either.

build("v2") is the torch-hub DINOv2 model. build("v3") wraps timm's DINOv3 ViT-S/16 and exposes the same members the
scripts use: forward_features(x, masks) -> dict, prepare_tokens_with_masks, blocks (callable with one argument),
norm, mask_token, num_register_tokens. DINOv3 has 1 class token + 4 register tokens and rotary position encoding.
load(path) picks the architecture from the checkpoint's keys.
"""
from __future__ import annotations
import torch, torch.nn as nn

PATCH = {"v2": 14, "v3": 16}

class _Blk(nn.Module):
    """A timm DINOv3 block that reads the rotary position encoding from its owner, so callers can do blk(z)."""
    def __init__(self, blk: nn.Module, owner: list) -> None:
        super().__init__(); self.blk = blk; self._owner = owner
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.blk(z, rope=self._owner[0]._rope)

class V3(nn.Module):
    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        import timm
        m = timm.create_model("vit_small_patch16_dinov3_qkvb.lvd1689m", pretrained=pretrained, dynamic_img_size=True)
        self.patch_embed = m.patch_embed; self.cls_token = m.cls_token; self.reg_token = m.reg_token; self.rope = m.rope; self.norm = m.norm
        self.blocks = nn.ModuleList([_Blk(b, [self]) for b in m.blocks]); self.mask_token = nn.Parameter(torch.zeros(1, 384))
        self.num_register_tokens = 4; self.patch_size = 16; self.embed_dim = 384; self._rope = None
        assert isinstance(m.norm_pre, nn.Identity) and m.pos_embed is None
    def prepare_tokens_with_masks(self, x: torch.Tensor, masks: torch.Tensor | None = None) -> torch.Tensor:
        x = self.patch_embed(x); B, H, W, C = x.shape; x = x.reshape(B, H*W, C)
        if masks is not None: x = torch.where(masks.bool().unsqueeze(-1), self.mask_token.to(x.dtype).unsqueeze(0), x)
        self._rope = self.rope.get_embed(shape=(H, W))
        return torch.cat([self.cls_token.expand(B, -1, -1), self.reg_token.expand(B, -1, -1), x], 1)
    def forward_features(self, x: torch.Tensor, masks: torch.Tensor | None = None) -> dict:
        z = self.prepare_tokens_with_masks(x, masks)
        for blk in self.blocks: z = blk(z)
        z = self.norm(z)
        return {"x_norm_clstoken": z[:, 0], "x_norm_regtokens": z[:, 1:5], "x_norm_patchtokens": z[:, 5:]}

def build(arch: str) -> nn.Module:
    if arch == "v3": return V3()
    return torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", source="github", verbose=False)

def arch_of(path: str) -> str:
    """'v2' or 'v3' for "stock", "stock3" or a checkpoint with a 'teacher' state dict."""
    if path in ("stock", "stock3"): return "v3" if path == "stock3" else "v2"
    return "v3" if "reg_token" in torch.load(path, map_location="cpu", weights_only=False)["teacher"] else "v2"

def load(path: str, dev: str = "cuda") -> nn.Module:
    m = build(arch_of(path)).to(dev).eval()
    if path not in ("stock", "stock3"): m.load_state_dict(torch.load(path, map_location=dev, weights_only=False)["teacher"])
    m.arch = arch_of(path); return m
