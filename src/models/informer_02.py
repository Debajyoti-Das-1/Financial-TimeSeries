import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# ===============================
# Improved ProbSparse Attention
# ===============================

class ProbSparseAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1, factor=5):
        """
        factor: multiplier for the log(L) sampling size. 
        Higher factor = more keys sampled (better accuracy, higher compute).
        """
        super().__init__()
        self.n_heads = n_heads
        self.d_model = d_model
        self.scale = (d_model // n_heads) ** -0.5
        self.factor = factor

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

        # ---- 1. Sample Keys for O(L log L) Sparsity Measurement ----
        U_part = self.factor * math.ceil(math.log(L)) 
        U = min(U_part, L)
        
        sample_indices = torch.randperm(L, device=x.device)[:U]
        K_sample = K[:, :, sample_indices, :]  # (B, H, U, d_head)

        # ---- 2. Compute sparsity measure ONLY against sampled keys ----
        scores_sample = torch.matmul(Q, K_sample.transpose(-2, -1)) * self.scale
        sparsity_measure = scores_sample.max(dim=-1).values - scores_sample.mean(dim=-1)

        # ---- 3. Select top-k queries based on sparsity ----
        top_k = min(U_part, L) # Usually top_k matches the sample size mathematically
        _, top_indices = torch.topk(sparsity_measure, top_k, dim=-1)

        # ---- 4. Gather selected queries ----
        Q_selected = torch.gather(
            Q, 
            2, 
            top_indices.unsqueeze(-1).expand(-1, -1, -1, d_head)
        )

        # ---- 5. Compute full attention ONLY for selected queries ----
        scores_selected = torch.matmul(Q_selected, K.transpose(-2, -1)) * self.scale
        
        # Numerical stability
        scores_selected = scores_selected - scores_selected.max(dim=-1, keepdim=True).values
        attn = self.dropout(torch.softmax(scores_selected, dim=-1))
        context = torch.matmul(attn, V)  # (B, H, top_k, d_head)

        # ---- 6. Scatter and Fallback ----
        output = torch.zeros_like(Q)
        output.scatter_(
            2, 
            top_indices.unsqueeze(-1).expand(-1, -1, -1, d_head), 
            context
        )

        # Mean fallback for non-selected
        V_mean = V.mean(dim=2, keepdim=True)
        mask = torch.zeros(B, H, L, 1, device=x.device)
        mask.scatter_(2, top_indices.unsqueeze(-1), 1)

        output = output + (1 - mask) * V_mean
        output = output.transpose(1, 2).contiguous().view(B, L, D)

        return self.out_proj(output)

# ===============================
# Distillation Layer (New)
# ===============================


class ConvLayer(nn.Module):
    def __init__(self, c_in):
        super(ConvLayer, self).__init__()
        self.downConv = nn.Conv1d(
            in_channels=c_in,
            out_channels=c_in,
            kernel_size=3,
            padding=1,
            padding_mode='circular'
        )
        self.norm = nn.BatchNorm1d(c_in)
        self.activation = nn.ELU()
        self.maxPool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        # x is (B, L, D), Conv1d expects (B, D, L)
        x = x.permute(0, 2, 1)
        x = self.downConv(x)
        x = self.norm(x)
        x = self.activation(x)
        x = self.maxPool(x)
        # return to (B, L//2, D)
        return x.permute(0, 2, 1)

# ===============================
# Encoder Layer
# ===============================

class InformerEncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, dim_ff, dropout=0.1, factor=5):
        super().__init__()
        self.attn = ProbSparseAttention(d_model, n_heads, dropout, factor)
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
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

# ===============================
# InformerLite Model
# ===============================

class Informer02(nn.Module):
    def __init__(
        self,
        seq_len,      # <-- Added required parameter for flattening
        input_dim,
        horizon,
        d_model=64,
        n_heads=4,
        num_layers=3,
        dim_ff=128,
        dropout=0.1,
        factor=5
    ):
        super().__init__()
        self.input_dim = input_dim
        self.horizon = horizon
        self.seq_len = seq_len

        self.input_proj = nn.Linear(input_dim, d_model)
        self.positional_encoding = PositionalEncoding(d_model)

        self.layers = nn.ModuleList()
        self.convs = nn.ModuleList()

        for i in range(num_layers):
            self.layers.append(InformerEncoderLayer(d_model, n_heads, dim_ff, dropout, factor))
            # Add distillation layer after every encoder layer EXCEPT the last one
            if i < num_layers - 1:
                self.convs.append(ConvLayer(d_model))

        # Calculate the final sequence length after Distillation (halved at each conv)
        final_seq_len = seq_len
        for _ in range(num_layers - 1):
            final_seq_len = final_seq_len // 2

        # Flattened size for the fully connected layer
        self.flatten_size = final_seq_len * d_model
        
        self.output_layer = nn.Linear(self.flatten_size, horizon * input_dim)

    def forward(self, x):
        # 1. Project and encode
        x = self.input_proj(x)
        x = self.positional_encoding(x)

        # 2. Encoder stack with Distillation
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.convs):
                x = self.convs[i](x)

        # 3. Flatten the sequence for prediction
        x = x.reshape(x.size(0), -1)  # (B, final_seq_len * d_model)
        
        # 4. Predict horizon
        x = self.output_layer(x)

        return x.view(x.size(0), self.horizon, self.input_dim)