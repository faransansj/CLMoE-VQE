"""Adapter-free SEMA ViT, with the native timm q/k/v conversion.

Both model names resolve exactly as in SEMA 5a45512. Pretrained downloads
must be prepared on the login node; compute jobs run with offline caches.
"""
import hashlib
from functools import partial

import timm
import torch
from torch import nn
from timm.models.vision_transformer import PatchEmbed


class Attention(nn.Module):
    def __init__(self, dim=768, num_heads=12):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(dim, dim, bias=True)
        self.k_proj = nn.Linear(dim, dim, bias=True)
        self.v_proj = nn.Linear(dim, dim, bias=True)
        self.attn_drop = nn.Dropout(0.0)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(0.0)

    def _shape(self, tensor, batch, tokens):
        return tensor.view(batch, tokens, self.num_heads, self.head_dim).transpose(1, 2).contiguous().view(batch * self.num_heads, tokens, self.head_dim)

    def forward(self, x):
        batch, tokens, dim = x.shape
        q = self._shape(self.q_proj(x), batch, tokens)
        k = self._shape(self.k_proj(x), batch, tokens)
        v = self._shape(self.v_proj(x), batch, tokens)
        weights = torch.bmm(q, k.transpose(1, 2)) * self.scale
        weights = self.attn_drop(weights.softmax(dim=-1))
        x = torch.bmm(weights, v).view(batch, self.num_heads, tokens, self.head_dim)
        x = x.transpose(1, 2).reshape(batch, tokens, dim)
        return self.proj_drop(self.proj(x))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(768, eps=1e-6)
        self.attn = Attention()
        self.norm2 = nn.LayerNorm(768, eps=1e-6)
        self.fc1 = nn.Linear(768, 3072)
        self.fc2 = nn.Linear(3072, 768)
        self.act = nn.GELU()
        self.mlp_drop = nn.Dropout(0.0)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp_drop(self.fc2(self.mlp_drop(self.act(self.fc1(self.norm2(x))))))


class VisionTransformer(nn.Module):
    feature_dim = out_dim = num_features = 768

    def __init__(self):
        super().__init__()
        self.patch_embed = PatchEmbed(img_size=224, patch_size=16, in_chans=3, embed_dim=768)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 768))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.patch_embed.num_patches + 1, 768))
        self.pos_drop = nn.Dropout(0.0)
        self.blocks = nn.Sequential(*(Block() for _ in range(12)))
        self.norm = partial(nn.LayerNorm, eps=1e-6)(768)

    def train(self, mode=True):
        """Keep frozen-backbone dropout off even through native train calls."""
        return super().train(False)

    def forward(self, x):
        x = self.patch_embed(x)
        x = torch.cat((self.cls_token.expand(x.shape[0], -1, -1), x), dim=1)
        x = self.pos_drop(x + self.pos_embed)
        return self.norm(self.blocks(x))[:, 0]


def state_sha256(state):
    """Canonical name/dtype/shape/content identity, independent of pickle format."""
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode() + b'\0')
        digest.update(str(value.dtype).encode() + b'\0')
        digest.update(str(tuple(value.shape)).encode() + b'\0')
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def create_backbone(backbone_type):
    names = {
        "pretrained_vit_b16_224_adapter": "vit_base_patch16_224",
        "pretrained_vit_b16_224_in21k_adapter": "vit_base_patch16_224_in21k",
    }
    if backbone_type not in names:
        raise ValueError("Unsupported D backbone: " + backbone_type)
    source_name = names[backbone_type]
    source = timm.create_model(source_name, pretrained=True, num_classes=0)
    pretrained_cfg = dict(source.pretrained_cfg)
    converted = {}
    for name, tensor in source.state_dict().items():
        if ".qkv." in name:
            for projection, value in zip(("q_proj", "k_proj", "v_proj"), tensor.chunk(3, dim=0)):
                converted[name.replace("qkv", projection)] = value
        else:
            converted[name.replace("mlp.fc", "fc")] = tensor
    model = VisionTransformer()
    model.load_state_dict(converted, strict=True)
    identity = {"timm_model": source_name, "state_sha256": state_sha256(converted),
                "pretrained_cfg": pretrained_cfg}
    model.requires_grad_(False)
    model.eval()
    return model, identity
