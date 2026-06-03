#!/usr/bin/env python3
"""
Prefix Transformer architecture for Collatz dynamics.

Small architecture: 4 layers, 128 dim, 4 heads.
Input: (batch, seq_len, 5) continuous feature tokens.
Output: classification logits for each target.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding."""
    def __init__(self, d_model, max_len=64):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class CollatzTransformer(nn.Module):
    """
    Prefix Transformer for Collatz orbit prediction.

    Args:
        input_dim: number of features per token (5)
        d_model: transformer hidden dim (128)
        nhead: number of attention heads (4)
        num_layers: number of transformer layers (4)
        num_classes: dict mapping target name -> num classes
        dropout: dropout rate
        max_len: max sequence length
    """
    def __init__(self, input_dim=5, d_model=128, nhead=4, num_layers=4,
                 num_classes=None, dropout=0.1, max_len=64):
        super().__init__()

        if num_classes is None:
            num_classes = {
                'stopping_time_residual_decile': 10,
                'max_altitude_log2_residual_decile': 10,
                'family_guarded': 101,
            }

        self.d_model = d_model
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_enc = PositionalEncoding(d_model, max_len)
        self.dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,  # Pre-norm for stability
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

        # Classification heads
        self.heads = nn.ModuleDict()
        for name, nc in num_classes.items():
            self.heads[name] = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, nc),
            )

    def forward(self, tokens, mask=None, target=None):
        """
        Args:
            tokens: (batch, seq_len, input_dim)
            mask: (batch, seq_len) - 1 for real tokens, 0 for padding
            target: which head to use (str). If None, returns dict of all.

        Returns:
            logits: (batch, num_classes) or dict of logits
        """
        # Project input features to d_model
        x = self.input_proj(tokens)  # (B, L, d_model)
        x = self.pos_enc(x)
        x = self.dropout(x)

        # Create attention mask (True = ignore)
        if mask is not None:
            src_key_padding_mask = (mask == 0)  # True where padding
        else:
            src_key_padding_mask = None

        # Transformer encoder
        x = self.encoder(x, src_key_padding_mask=src_key_padding_mask)
        x = self.norm(x)

        # Pool: mean over non-padded positions
        if mask is not None:
            mask_expanded = mask.unsqueeze(-1)  # (B, L, 1)
            x = (x * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1)
        else:
            x = x.mean(dim=1)

        # Classification
        if target is not None:
            return self.heads[target](x)
        else:
            return {name: head(x) for name, head in self.heads.items()}

    def get_embeddings(self, tokens, mask=None):
        """Get the pooled representation before classification heads."""
        x = self.input_proj(tokens)
        x = self.pos_enc(x)
        x = self.encoder(x, src_key_padding_mask=(mask == 0) if mask is not None else None)
        x = self.norm(x)
        if mask is not None:
            mask_expanded = mask.unsqueeze(-1)
            x = (x * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1)
        else:
            x = x.mean(dim=1)
        return x


if __name__ == '__main__':
    # Quick test
    model = CollatzTransformer()
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Heads: {list(model.heads.keys())}")

    # Test forward pass
    B, L = 4, 20
    tokens = torch.randn(B, L, 5)
    mask = torch.ones(B, L)
    mask[:, -5:] = 0  # last 5 are padding

    out = model(tokens, mask)
    for name, logits in out.items():
        print(f"  {name}: {logits.shape}")

    # Test single target
    logits = model(tokens, mask, target='family_guarded')
    print(f"  Single target: {logits.shape}")

    # Test embeddings
    emb = model.get_embeddings(tokens, mask)
    print(f"  Embeddings: {emb.shape}")
