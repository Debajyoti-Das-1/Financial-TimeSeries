import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation, dropout):
        super().__init__()

        padding = (kernel_size - 1) * dilation

        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            padding=padding,
            dilation=dilation,
        )
        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size,
            padding=padding,
            dilation=dilation,
        )

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

        # 1x1 conv if channels mismatch
        self.downsample = (
            nn.Conv1d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else None
        )

    def forward(self, x):
        out = self.conv1(x)
        out = out[:, :, :-self.conv1.padding[0]]  # remove extra padding
        out = self.relu(out)
        out = self.dropout(out)

        out = self.conv2(out)
        out = out[:, :, :-self.conv2.padding[0]]
        out = self.relu(out)
        out = self.dropout(out)

        residual = x if self.downsample is None else self.downsample(x)

        return out + residual


class TCNModel(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim,
        horizon,
        num_levels=6,
        kernel_size=3,
        dropout=0.2,
    ):
        super().__init__()

        layers = []
        in_channels = input_dim

        for i in range(num_levels):
            dilation = 2 ** i
            layers.append(
                ResidualBlock(
                    in_channels,
                    hidden_dim,
                    kernel_size,
                    dilation,
                    dropout,
                )
            )
            in_channels = hidden_dim

        self.network = nn.Sequential(*layers)

        self.input_dim = input_dim
        self.horizon = horizon
        self.final_linear = nn.Linear(hidden_dim, horizon * input_dim)

    def forward(self, x):
        # x shape: (batch, seq_len, features)
        x = x.transpose(1, 2)  # to (batch, channels, seq_len)

        out = self.network(x)

        # take last timestep
        out = out[:, :, -1]
        out = self.final_linear(out)
        out = out.view(out.size(0), self.horizon, self.input_dim)
        return out