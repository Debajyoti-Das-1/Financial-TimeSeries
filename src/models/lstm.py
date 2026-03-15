# src/models/lstm.py

import torch
import torch.nn as nn


class LSTMModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, horizon, num_layers=2, dropout=0.1):
        super(LSTMModel, self).__init__()

        self.horizon = horizon
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
        )

        # Project last hidden state → horizon × input_dim
        self.fc = nn.Linear(hidden_dim, horizon * input_dim)

    def forward(self, x):
        # x shape: (batch, seq_len, input_dim)

        lstm_out, _ = self.lstm(x)

        # Take last time step
        last_hidden = lstm_out[:, -1, :]

        output = self.fc(last_hidden)

        # Reshape to (batch, horizon, input_dim)
        output = output.view(-1, self.horizon, self.input_dim)

        return output