import torch
import torch.nn as nn

from .transformer_blocks import EncoderLayer


class TransformerEncoder(nn.Module):
    """
    Transformer Encoder for DST2V-Transformer.
    Stacks multiple EncoderLayer blocks.
    """

    def __init__(
        self,
        input_dim,
        d_model=64,
        num_heads=8,
        d_ff=256,
        num_layers=2,
        dropout=0.1,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.d_model = d_model

        # Project input features to model dimension
        self.input_projection = nn.Linear(input_dim, d_model)

        # Encoder layers
        self.layers = nn.ModuleList(
            [
                EncoderLayer(d_model, num_heads, d_ff, dropout)
                for _ in range(num_layers)
            ]
        )

        self.dropout = nn.Dropout(dropout)

        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, mask=None):
        """
        Parameters
        ----------
        x : tensor
            Shape: (batch_size, seq_len, input_dim)

        mask : tensor or None
            Optional attention mask

        Returns
        -------
        tensor
            Shape: (batch_size, seq_len, d_model)
        """

        # Project input features
        x = self.input_projection(x)

        x = self.dropout(x)

        # Pass through stacked encoder layers
        for layer in self.layers:
            x = layer(x, mask)

        # Final normalization
        x = self.norm(x)

        return x