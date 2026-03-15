import torch
import torch.nn as nn


class CNN1DModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, horizon):
        super(CNN1DModel, self).__init__()

        self.horizon = horizon
        self.input_dim = input_dim

        self.conv1 = nn.Conv1d(
            in_channels=input_dim,
            out_channels=hidden_dim,
            kernel_size=3,
            padding=1,
        )

        self.conv2 = nn.Conv1d(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            kernel_size=3,
            padding=1,
        )

        self.relu = nn.ReLU()

        self.fc = nn.Linear(hidden_dim, horizon * input_dim)

    def forward(self, x):
        # x: (batch, seq_len, input_dim)

        x = x.permute(0, 2, 1)  # → (batch, input_dim, seq_len)

        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))

        # Global average pooling over time
        x = x.mean(dim=2)  # (batch, hidden_dim)

        x = self.fc(x)

        x = x.view(-1, self.horizon, self.input_dim)

        return x