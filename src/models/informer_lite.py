import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ===============================
# Improved ProbSparse Attention
# ===============================

class ProbSparseAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1, top_k=32):
        super().__init__()
        self.n_heads = n_heads
        self.d_model = d_model
        self.top_k = top_k
        self.scale = (d_model // n_heads) ** -0.5

        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, L, D = x.shape
        H = self.n_heads
        d_head = D // H

        # QKV projection
        qkv = self.qkv(x)
        qkv = qkv.view(B, L, 3, H, d_head).permute(2, 0, 3, 1, 4)
        Q, K, V = qkv[0], qkv[1], qkv[2]  # (B, H, L, d_head)

        # ---- Compute full rough attention scores ONCE ----
        scores_full = torch.matmul(Q, K.transpose(-2, -1)) * self.scale  # (B,H,L,L)

        # ---- Sparsity criterion: sharpness measure ----
        sparsity_measure = scores_full.max(dim=-1).values - scores_full.mean(dim=-1)

        top_k = min(self.top_k, L)
        _, top_indices = torch.topk(sparsity_measure, top_k, dim=-1)

        # ---- Gather selected queries ----
        Q_selected = torch.gather(
            Q,
            2,
            top_indices.unsqueeze(-1).expand(-1, -1, -1, d_head)
        )

        # ---- Compute attention for selected queries ----
        scores_selected = torch.matmul(Q_selected, K.transpose(-2, -1)) * self.scale

        # Numerical stability
        scores_selected = scores_selected - scores_selected.max(dim=-1, keepdim=True).values

        attn = torch.softmax(scores_selected, dim=-1)
        attn = self.dropout(attn)

        context = torch.matmul(attn, V)  # (B,H,top_k,d_head)

        # ---- Initialize output ----
        output = torch.zeros_like(Q)

        # Scatter selected context back
        output.scatter_(
            2,
            top_indices.unsqueeze(-1).expand(-1, -1, -1, d_head),
            context
        )

        # ---- Mean fallback for non-selected ----
        V_mean = V.mean(dim=2, keepdim=True)

        mask = torch.zeros(B, H, L, 1, device=x.device)
        mask.scatter_(2, top_indices.unsqueeze(-1), 1)

        output = output + (1 - mask) * V_mean

        output = output.transpose(1, 2).contiguous().view(B, L, D)

        return self.out_proj(output)


# ===============================
# Encoder Layer
# ===============================

class InformerEncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, dim_ff, dropout=0.1):
        super().__init__()

        self.attn = ProbSparseAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)

        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Linear(dim_ff, d_model),
        )

        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.dropout(self.attn(x))
        x = self.norm1(x)

        x = x + self.dropout(self.ff(x))
        x = self.norm2(x)

        return x


# ===============================
# Positional Encoding
# ===============================

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(0, d_model, 2) *
            (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


# ===============================
# InformerLite Model
# ===============================

class InformerLite(nn.Module):
    def __init__(
        self,
        input_dim,
        horizon,
        d_model=64,
        n_heads=4,
        num_layers=3,
        dim_ff=128,
        dropout=0.1,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.horizon = horizon

        self.input_proj = nn.Linear(input_dim, d_model)
        self.positional_encoding = PositionalEncoding(d_model)

        self.layers = nn.ModuleList([
            InformerEncoderLayer(d_model, n_heads, dim_ff, dropout)
            for _ in range(num_layers)
        ])

        self.output_layer = nn.Linear(d_model, horizon * input_dim)

    def forward(self, x):
        # Project input
        x = self.input_proj(x)

        # Add positional encoding
        x = self.positional_encoding(x)

        # Encoder stack
        for layer in self.layers:
            x = layer(x)

        # Use last token representation
        x = x[:, -1, :]
        x = self.output_layer(x)

        return x.view(x.size(0), self.horizon, self.input_dim)