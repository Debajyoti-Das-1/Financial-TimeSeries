# src/data/dataset.py

import torch
from torch.utils.data import Dataset
import numpy as np


class TimeSeriesDataset(Dataset):
    def __init__(self, dataframe, window_size, horizon):
        """
        dataframe: pandas DataFrame (already split)
        window_size: input sequence length
        horizon: forecast horizon
        """

        self.window_size = window_size
        self.horizon = horizon

        # Drop Date column
        self.data = dataframe.iloc[:, 1:].values.astype(np.float32)

        if len(self.data) <= window_size + horizon:
            raise ValueError("Dataset too small for given window_size and horizon.")

        self.X, self.y = self._create_windows()

    def _create_windows(self):
        X = []
        y = []

        total_length = len(self.data)

        for i in range(total_length - self.window_size - self.horizon + 1):
            X.append(self.data[i : i + self.window_size])
            y.append(
                self.data[
                    i + self.window_size : i + self.window_size + self.horizon
                ]
            )

        return np.array(X), np.array(y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.X[idx], dtype=torch.float32),
            torch.tensor(self.y[idx], dtype=torch.float32),
        )