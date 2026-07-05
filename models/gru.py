# models/gru.py

from __future__ import annotations

import torch
from torch import nn


class GRURegressor(nn.Module):
    """
    Two-input GRU regression model.

    Input 1:
        environmental sensor time-series
        shape = (batch_size, window_size, 3)

    Input 2:
        scalar sample features
        shape = (batch_size, 4)

    Output:
        current_moisture
        remaining_turn_time
    """

    def __init__(
        self,
        sensor_input_size: int = 3,
        scalar_input_size: int = 4,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
        output_size: int = 2,
    ):
        super().__init__()

        self.gru = nn.GRU(
            input_size=sensor_input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )

        self.scalar_encoder = nn.Sequential(
            nn.Linear(scalar_input_size, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
        )

        self.regressor = nn.Sequential(
            nn.Linear(hidden_size + 32, 64),
            nn.ReLU(),
            nn.Linear(64, output_size),
        )

    def forward(
        self,
        sensor_sequence: torch.Tensor,
        scalar_features: torch.Tensor,
    ) -> torch.Tensor:
        gru_output, _ = self.gru(sensor_sequence)

        sensor_embedding = gru_output[:, -1, :]
        scalar_embedding = self.scalar_encoder(scalar_features)

        combined = torch.cat(
            [sensor_embedding, scalar_embedding],
            dim=1,
        )

        prediction = self.regressor(combined)

        return prediction