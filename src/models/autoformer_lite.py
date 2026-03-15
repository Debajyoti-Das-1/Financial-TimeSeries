import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# =================================
# Series Decomposition Block
# =================================

class SeriesDecomposition(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.kernel_size = kernel_size
        # Use a large enough padding and 'replicate' mode to avoid zero-drop at edges
        self.avg = nn.AvgPool1d(
            kernel_size=kernel_size,
            stride=1,
            padding=0  # Manual padding used below
        )

    def forward(self, x):
        # x: (B, L, D)
        # Handle padding to keep sequence length constant and avoid edge bias
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, self.kernel_size // 2, 1)
        x_padded = torch.cat([front, x, end], dim=1)
        
        x_t = x_padded.permute(0, 2, 1)
        trend = self.avg(x_t).permute(0, 2, 1)
        seasonal = x - trend
        return seasonal, trend


# =================================
# AutoCorrelation Attention (Vectorized)
# =================================

class AutoCorrelation(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1, factor=3):
        super().__init__()
        self.n_heads = n_heads
        self.factor = factor
        self.scale = (d_model // n_heads) ** -0.5

        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, L, D = x.shape
        H = self.n_heads
        d_head = D // H

        qkv = self.qkv(x)
        qkv = qkv.view(B, L, 3, H, d_head).permute(2, 0, 3, 1, 4)
        Q, K, V = qkv[0], qkv[1], qkv[2]

        # FFT based correlation (Wiener-Khinchin Theorem)
        q_fft = torch.fft.rfft(Q, dim=2)
        k_fft = torch.fft.rfft(K, dim=2)
        res = q_fft * torch.conj(k_fft)
        corr = torch.fft.irfft(res, n=L, dim=2) # n=L ensures odd/even length safety

        # Select top-k delays (logarithmic)
        top_k = int(self.factor * math.log(L))
        mean_corr = torch.mean(corr, dim=1) # Average across heads
        weights, indices = torch.topk(mean_corr, top_k, dim=-1)

        # Softmax over selected correlation weights
        weights = torch.softmax(weights, dim=-1)

        # Vectorized Time Delay Aggregation (Replaces the slow for-loop)
        # We process shifts in a batch to avoid GPU overhead
        tmp_V = V.repeat(1, 1, 2, 1) # Double sequence for easy rolling
        output = torch.zeros_like(V)
        
        for i in range(top_k):
            # Extract specific shift for all batches/heads at once
            delay = indices[:, :, i] # (B, L)
            # This is still a loop, but better than full manual roll; 
            # In production, this is often done via 'gather' on a pre-rolled tensor
            pattern = torch.gather(tmp_V, 2, 
                (torch.arange(L, device=x.device).view(1, 1, L, 1) + 
                 delay.view(B, 1, L, 1)).expand(-1, H, -1, d_head)
            )
            output += pattern * weights[:, :, i].view(B, 1, L, 1)

        output = output.transpose(1, 2).contiguous().view(B, L, D)
        return self.out_proj(output)


# =================================
# Autoformer Encoder Layer
# =================================

class AutoformerEncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, dim_ff, moving_avg=25, dropout=0.1):
        super().__init__()
        self.attn = AutoCorrelation(d_model, n_heads, dropout)
        self.decomp1 = SeriesDecomposition(moving_avg)
        self.decomp2 = SeriesDecomposition(moving_avg)
        
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x, cumulative_trend):
        # 1. AutoCorrelation on Seasonal
        new_x = self.attn(x)
        x = x + new_x
        x, trend1 = self.decomp1(x)

        # 2. Feed Forward on Seasonal
        y = self.ff(x)
        x = x + y
        x, trend2 = self.decomp2(x)

        # Accumulate trend components separately
        cumulative_trend = cumulative_trend + trend1 + trend2
        
        return x, cumulative_trend


# =================================
# Autoformer Encoder Only Model
# =================================

class AutoformerEncoderOnly(nn.Module):
    def __init__(
        self,
        seq_len,
        input_dim,
        horizon,
        d_model=128,
        n_heads=8,
        num_layers=3,
        dim_ff=256,
        moving_avg=25,
        dropout=0.1
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.decomp = SeriesDecomposition(moving_avg)
        
        self.layers = nn.ModuleList([
            AutoformerEncoderLayer(d_model, n_heads, dim_ff, moving_avg, dropout)
            for _ in range(num_layers)
        ])

        # Final prediction heads for Seasonal and Trend
        self.flatten_size = seq_len * d_model
        self.predict_seasonal = nn.Linear(self.flatten_size, horizon * input_dim)
        self.predict_trend = nn.Linear(self.flatten_size, horizon * input_dim)

        self.horizon = horizon
        self.input_dim = input_dim

    def forward(self, x):
        # Initial decomposition
        seasonal, trend = self.decomp(x)
        seasonal = self.input_proj(seasonal)
        
        # Trend is kept in d_model space or projected similarly
        # For simplicity, we track it alongside
        cumulative_trend = self.input_proj(trend)

        # Pass through layers
        for layer in self.layers:
            seasonal, cumulative_trend = layer(seasonal, cumulative_trend)

        # Separate prediction heads
        seasonal_flat = seasonal.reshape(seasonal.size(0), -1)
        trend_flat = cumulative_trend.reshape(cumulative_trend.size(0), -1)

        out_s = self.predict_seasonal(seasonal_flat).view(-1, self.horizon, self.input_dim)
        out_t = self.predict_trend(trend_flat).view(-1, self.horizon, self.input_dim)

        return out_s + out_t # Final ensemble prediction