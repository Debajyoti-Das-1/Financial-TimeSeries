import torch
import torch.nn as nn

from .transformer_blocks import DecoderLayer, generate_causal_mask


class TransformerDecoder(nn.Module):
    """
    Transformer Decoder for DST2V-Transformer.
    Stacks multiple DecoderLayer blocks.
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

        # Project decoder inputs to model dimension
        self.input_projection = nn.Linear(input_dim, d_model)

        # Decoder layers
        self.layers = nn.ModuleList(
            [
                DecoderLayer(d_model, num_heads, d_ff, dropout)
                for _ in range(num_layers)
            ]
        )

        self.dropout = nn.Dropout(dropout)

        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, enc_out):
        """
        Parameters
        ----------
        x : tensor
            Decoder input
            Shape: (batch_size, target_len, input_dim)

        enc_out : tensor
            Encoder output
            Shape: (batch_size, seq_len, d_model)

        Returns
        -------
        tensor
            Shape: (batch_size, target_len, d_model)
        """

        device = x.device
        batch_size, target_len, _ = x.shape

        # Project to model dimension
        x = self.input_projection(x)
        x = self.dropout(x)

        # Generate causal mask
        self_mask = generate_causal_mask(target_len, device)

        # Pass through decoder layers
        for layer in self.layers:
            x = layer(x, enc_out, self_mask)

        # Final normalization
        x = self.norm(x)

        return x