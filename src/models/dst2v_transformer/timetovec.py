import torch
import torch.nn as nn


class Time2Vec(nn.Module):
    """
    PyTorch implementation of Time2Vec.

    Reference:
    Kazemi et al., Time2Vec: Learning a Vector Representation of Time
    """

    def __init__(self, k: int):
        """
        Parameters
        ----------
        k : int
            Dimension of the time embedding.
            (1 linear + k-1 periodic components)
        """
        super(Time2Vec, self).__init__()

        self.k = k

        # Linear component parameters
        self.w0 = nn.Parameter(torch.randn(1))
        self.b0 = nn.Parameter(torch.randn(1))

        # Periodic components parameters
        self.w = nn.Parameter(torch.randn(k - 1))
        self.b = nn.Parameter(torch.randn(k - 1))

    def forward(self, tau):
        """
        Parameters
        ----------
        tau : tensor
            Shape (batch_size, seq_len)

        Returns
        -------
        tensor
            Shape (batch_size, seq_len, k)
        """

        # Expand tau
        tau = tau.unsqueeze(-1)  # (batch, seq_len, 1)

        # Linear term
        linear_term = self.w0 * tau + self.b0  # (batch, seq_len, 1)

        # Periodic terms
        periodic_term = torch.sin(tau * self.w + self.b)  # (batch, seq_len, k-1)

        # Concatenate
        time_embedding = torch.cat([linear_term, periodic_term], dim=-1)

        return time_embedding