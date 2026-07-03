# models/gru.py

from __future__ import annotations

import torch
from torch import nn


class GRURegressor(nn.Module):
    """
    GRU model for multi-output regression.

    Input shape:
        (batch_size, window_size, num_features)

    Output shape:
        (batch_size, 2)

    Output values:
        - current_moisture
        - remaining_turn_time
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
        output_size: int = 2,
    ):
        super().__init__()

        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )

        self.regressor = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, hidden = self.gru(x)

        last_hidden = output[:, -1, :]

        prediction = self.regressor(last_hidden)

        return prediction