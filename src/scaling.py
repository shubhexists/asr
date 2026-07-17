"""
Reusable building blocks for the Zipformer-inspired encoder, built from
standard PyTorch primitives rather than icefall's custom ops. See README.md.
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    """Standard sinusoidal absolute positional encoding, added to the input."""

    # Explicit type: nn.Module.__getattr__ returns Tensor | Module, which breaks slicing pe below.
    pe: torch.Tensor

    def __init__(self, d_model: int, max_len: int = 20000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        t = x.size(1)
        x = x + self.pe[:, :t, :].to(dtype=x.dtype)
        return self.dropout(x)


class FeedForwardModule(nn.Module):
    """Macaron-style half-step feedforward: x + 0.5 * FF(LN(x))."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, d_ff)
        self.activation = nn.SiLU()
        self.dropout1 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        x = self.linear1(x)
        x = self.activation(x)
        x = self.dropout1(x)
        x = self.linear2(x)
        x = self.dropout2(x)
        return residual + 0.5 * x


class ConvolutionModule(nn.Module):
    """Conformer-style depthwise conv module, added as a residual. Padded
    positions are zeroed before the depthwise conv so padding can't leak into
    real frames through the receptive field.
    """

    def __init__(self, d_model: int, kernel_size: int = 15, dropout: float = 0.1):
        super().__init__()
        assert kernel_size % 2 == 1, "kernel_size must be odd for symmetric same-padding"
        self.norm = nn.LayerNorm(d_model)
        self.pointwise_conv1 = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.depthwise_conv = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=(kernel_size - 1) // 2,
            groups=d_model,
        )
        # LayerNorm instead of BatchNorm1d: BatchNorm is unstable at small batch sizes.
        self.norm_mid = nn.LayerNorm(d_model)
        self.activation = nn.SiLU()
        self.pointwise_conv2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: (B, T, D); pad_mask: (B, T) bool, True at padded positions
        residual = x
        x = self.norm(x)
        if pad_mask is not None:
            x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)

        x = x.transpose(1, 2)  # (B, D, T)
        x = self.pointwise_conv1(x)  # (B, 2D, T)
        x = F.glu(x, dim=1)  # (B, D, T)

        if pad_mask is not None:
            x = x.masked_fill(pad_mask.unsqueeze(1), 0.0)

        x = self.depthwise_conv(x)  # (B, D, T)
        x = x.transpose(1, 2)  # (B, T, D)
        x = self.norm_mid(x)
        x = x.transpose(1, 2)
        x = self.activation(x)
        x = self.pointwise_conv2(x)
        x = x.transpose(1, 2)  # (B, T, D)
        x = self.dropout(x)
        return residual + x


class SelfAttentionModule(nn.Module):
    """Pre-norm multi-head self-attention, added as a residual."""

    def __init__(self, d_model: int, nhead: int, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.mha = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=nhead, dropout=dropout, batch_first=True
        )

    def forward(self, x: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # pad_mask: (B, T) bool, True at padded positions (key_padding_mask semantics)
        residual = x
        x = self.norm(x)
        out, _ = self.mha(x, x, x, key_padding_mask=pad_mask, need_weights=False)
        return residual + out


def conv_subsample_length(lengths: torch.Tensor, num_layers: int = 2, kernel_size: int = 3, stride: int = 2, padding: int = 1) -> torch.Tensor:
    """Exact output lengths after `num_layers` stride-2 convs, matching
    Conv2dSubsampling. Getting this wrong silently corrupts CTC input_lengths.
    """
    out = lengths
    for _ in range(num_layers):
        out = torch.div(out + 2 * padding - kernel_size, stride, rounding_mode="floor") + 1
    return out
