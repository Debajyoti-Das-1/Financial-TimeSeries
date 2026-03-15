import torch
import torch.nn as nn

from .timetovec import Time2Vec
from .encoder import TransformerEncoder
from .decoder import TransformerDecoder


class DST2VTransformer(nn.Module):
    """
    Dual-Stage Time2Vec Transformer for Multivariate Time Series Forecasting
    """

    def __init__(
        self,
        input_dim,
        output_dim,
        seq_len=128,
        pred_len=5,
        time_dim=2,
        d_model=64,
        num_heads=8,
        d_ff=256,
        num_encoder_layers=2,
        num_decoder_layers=2,
        dropout=0.1,
    ):
        super().__init__()

        self.seq_len = seq_len
        self.pred_len = pred_len
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.time_dim = time_dim

        # -----------------------------
        # Time2Vec
        # -----------------------------
        self.time2vec = Time2Vec(k=time_dim)

        # -----------------------------
        # Encoder
        # -----------------------------
        self.encoder = TransformerEncoder(
            input_dim=input_dim + time_dim,
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            num_layers=num_encoder_layers,
            dropout=dropout,
        )

        # -----------------------------
        # Decoder (MODIFIED)
        # -----------------------------
        # The decoder must also accept the time dimension concatenated with the target sequence
        self.decoder = TransformerDecoder(
            input_dim=output_dim + time_dim, 
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            num_layers=num_decoder_layers,
            dropout=dropout,
        )

        # -----------------------------
        # Forecast head
        # -----------------------------
        self.fc1 = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(d_model, output_dim)

    def forward(self, x, y=None):
        batch_size, seq_len, _ = x.shape
        
        # Ensures that generated tensors stay on your M4 Pro's MPS backend (or CUDA)
        device = x.device 

        # ---------------------------------
        # 1. Encoder Time Embedding
        # ---------------------------------
        enc_time_idx = torch.arange(seq_len, device=device).float().unsqueeze(0).repeat(batch_size, 1)
        enc_time_embed = self.time2vec(enc_time_idx)

        # Concatenate original data with time features [cite: 356, 415]
        enc_input = torch.cat([x, enc_time_embed], dim=-1)

        # ---------------------------------
        # 2. Encoder Pass
        # ---------------------------------
        enc_out = self.encoder(enc_input)

        # ---------------------------------
        # 3. Decoder Preparation
        # ---------------------------------
        # Use the very last historical observation as the realistic 'start' token
        start_token = x[:, -1:, :] 

        if y is not None:
            # --- TRAINING MODE (Teacher Forcing) ---
            # Shift target sequence right by 1 and prepend the start token
            y_prev = torch.cat([start_token, y[:, :-1, :]], dim=1)

            # Time indices for the decoder logically follow the encoder sequence
            dec_time_idx = torch.arange(seq_len, seq_len + self.pred_len, device=device).float().unsqueeze(0).repeat(batch_size, 1)
            dec_time_embed = self.time2vec(dec_time_idx)

            # Inject time context into the decoder target sequence
            dec_input = torch.cat([y_prev, dec_time_embed], dim=-1)

            dec_out = self.decoder(dec_input, enc_out)
            out = self.fc2(self.dropout(self.fc1(dec_out)))
            return out

        else:
            # --- INFERENCE MODE (Autoregressive Generation) ---
            # Pre-allocate memory for the entire prediction horizon to prevent GPU starvation
            # Shape: (batch_size, 1 (start_token) + pred_len, output_dim)
            current_y = torch.zeros((batch_size, 1 + self.pred_len, self.output_dim), device=device)
            current_y[:, 0:1, :] = start_token
            
            for step in range(self.pred_len):
                # Slice the sequence up to the current known step
                seq_in = current_y[:, :step + 1, :]
                
                # Generate time indices for the current sequence length
                dec_time_idx = torch.arange(seq_len, seq_len + step + 1, device=device).float()
                dec_time_idx = dec_time_idx.unsqueeze(0).repeat(batch_size, 1)
                dec_time_embed = self.time2vec(dec_time_idx)
                
                # Inject time context
                dec_input = torch.cat([seq_in, dec_time_embed], dim=-1)
                
                # Forward pass through decoder
                dec_out = self.decoder(dec_input, enc_out)
                
                # Extract the features for the absolute newest step
                next_step_features = dec_out[:, -1:, :]
                next_step_out = self.fc2(self.dropout(self.fc1(next_step_features)))
                
                # Insert the new prediction directly into the pre-allocated tensor
                current_y[:, step + 1:step + 2, :] = next_step_out
                
            # Return only the newly predicted steps (discarding the initial start token)
            return current_y[:, 1:, :]