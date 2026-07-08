import torch
import torch.nn as nn
from timm.models.layers import trunc_normal_


class PartDecoderLayer(nn.Module):
    """One PyTorch-1.8-compatible pre-LN decoder layer for part queries."""

    def __init__(self, part_dim, num_heads, ffn_dim, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(part_dim)
        self.self_attn = nn.MultiheadAttention(part_dim, num_heads, dropout=dropout)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(part_dim)
        self.cross_attn = nn.MultiheadAttention(part_dim, num_heads, dropout=dropout)
        self.drop2 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(part_dim)
        self.ffn = nn.Sequential(
            nn.Linear(part_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, part_dim),
            nn.Dropout(dropout),
        )
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0.0)

    def forward(self, q, memory):
        # q: [K, B, D], memory: [N, B, D]
        q_norm = self.norm1(q)
        q = q + self.drop1(self.self_attn(q_norm, q_norm, q_norm, need_weights=False)[0])

        cross_input = self.norm2(q)
        cross_output, cross_attn = self.cross_attn(
            cross_input,
            memory,
            memory,
            need_weights=True,
        )
        q = q + self.drop2(cross_output)
        q = q + self.ffn(self.norm3(q))
        return q, cross_attn


class PartAwareDecoder(nn.Module):
    """Part-aware transformer decoder over CLIP ViT patch tokens.

    Args:
        input_dim: CLIP ViT patch token dimension, e.g. 768 for ViT-B/16.
        part_dim: output dimension for each part feature.
        num_parts: number of learnable part queries K.
        num_heads: attention heads in self/cross attention.
        ffn_dim: hidden dimension of the decoder FFN.
        dropout: dropout probability.
        num_layers: number of decoder layers.

    Input:
        patch_tokens: [B, N, input_dim], where N is the number of ViT patch tokens.
    Output:
        part_features: [B, K, part_dim]
        cross_attention: [B, K, N]
    """

    def __init__(self, input_dim=768, part_dim=256, num_parts=3, num_heads=8,
                 ffn_dim=1024, dropout=0.1, num_layers=1):
        super().__init__()
        assert num_parts > 0
        assert part_dim > 0
        assert part_dim % num_heads == 0
        assert num_layers >= 1
        self.input_dim = input_dim
        self.part_dim = part_dim
        self.num_parts = num_parts

        self.patch_proj = nn.Linear(input_dim, part_dim)
        self.patch_norm = nn.LayerNorm(part_dim)
        self.part_queries = nn.Parameter(torch.empty(num_parts, part_dim))
        self.layers = nn.ModuleList([
            PartDecoderLayer(part_dim, num_heads, ffn_dim, dropout)
            for _ in range(num_layers)
        ])
        self.output_norm = nn.LayerNorm(part_dim)
        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.patch_proj.weight)
        if self.patch_proj.bias is not None:
            nn.init.constant_(self.patch_proj.bias, 0.0)
        nn.init.constant_(self.patch_norm.weight, 1.0)
        nn.init.constant_(self.patch_norm.bias, 0.0)
        nn.init.constant_(self.output_norm.weight, 1.0)
        nn.init.constant_(self.output_norm.bias, 0.0)
        trunc_normal_(self.part_queries, std=0.02)

    def _format_attention(self, attn, batch_size, num_patches):
        # PyTorch 1.8 returns [B, K, N] for unbatched sequence-first MHA.
        if attn.dim() == 3:
            if attn.shape == (batch_size, self.num_parts, num_patches):
                return attn
            if attn.shape == (self.num_parts, batch_size, num_patches):
                return attn.permute(1, 0, 2).contiguous()
            if attn.shape[0] == batch_size * self.num_parts and attn.shape[-1] == num_patches:
                return attn.reshape(batch_size, self.num_parts, num_patches)
        elif attn.dim() == 4:
            # Possible per-head format: [B, H, K, N] or [H, B, K, N].
            if attn.shape[0] == batch_size and attn.shape[2] == self.num_parts and attn.shape[3] == num_patches:
                return attn.mean(dim=1)
            if attn.shape[1] == batch_size and attn.shape[2] == self.num_parts and attn.shape[3] == num_patches:
                return attn.mean(dim=0)
        raise AssertionError("Unsupported attention weight shape: {}".format(tuple(attn.shape)))

    def forward(self, patch_tokens):
        assert patch_tokens.ndim == 3
        batch_size, num_patches, input_dim = patch_tokens.shape
        assert input_dim == self.input_dim

        memory = self.patch_norm(self.patch_proj(patch_tokens))  # [B, N, D]
        memory = memory.permute(1, 0, 2).contiguous()  # [N, B, D]
        queries = self.part_queries.unsqueeze(1).expand(-1, batch_size, -1)  # [K, B, D]

        cross_attn = None
        q = queries
        for layer in self.layers:
            q, cross_attn = layer(q, memory)

        q = self.output_norm(q)
        part_features = q.permute(1, 0, 2).contiguous()  # [B, K, D]
        cross_attention = self._format_attention(cross_attn, batch_size, num_patches)  # [B, K, N]
        cross_attention = cross_attention / (cross_attention.sum(dim=-1, keepdim=True) + 1e-12)

        assert part_features.shape == (batch_size, self.num_parts, self.part_dim)
        assert cross_attention.shape == (batch_size, self.num_parts, num_patches)
        return part_features, cross_attention
