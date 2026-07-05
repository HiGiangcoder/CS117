# dataset/dataset.py

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

from dataset.sliding_window import (
    SENSOR_COLUMNS,
    SCALAR_COLUMNS,
    TARGET_COLUMNS,
    build_model_inputs,
)


class CoffeeDryingWindowDataset(Dataset):
    """
    Dataset trả về 3 phần:

        sensor_sequence:
            shape = (window_size, 3)

        scalar_features:
            shape = (4,)

        target:
            shape = (2,)
    """

    def __init__(
        self,
        csv_path: str | Path,
        window_size: int = 8,
        sensor_scaler: StandardScaler | None = None,
        scalar_scaler: StandardScaler | None = None,
        target_scaler: StandardScaler | None = None,
        fit_scalers: bool = False,
    ):
        self.csv_path = Path(csv_path)
        self.window_size = window_size

        if not self.csv_path.exists():
            raise FileNotFoundError(f"CSV file not found: {self.csv_path}")

        df = pd.read_csv(self.csv_path)

        (
            self.sensor_raw,
            self.scalar_raw,
            self.target_raw,
            self.meta,
        ) = build_model_inputs(
            df=df,
            window_size=window_size,
        )

        if sensor_scaler is None:
            sensor_scaler = StandardScaler()

        if scalar_scaler is None:
            scalar_scaler = StandardScaler()

        if target_scaler is None:
            target_scaler = StandardScaler()

        if fit_scalers:
            sensor_scaler.fit(
                self.sensor_raw.reshape(-1, len(SENSOR_COLUMNS))
            )
            scalar_scaler.fit(self.scalar_raw)
            target_scaler.fit(self.target_raw)

        self.sensor_scaler = sensor_scaler
        self.scalar_scaler = scalar_scaler
        self.target_scaler = target_scaler

        sensor_scaled = sensor_scaler.transform(
            self.sensor_raw.reshape(-1, len(SENSOR_COLUMNS))
        ).reshape(self.sensor_raw.shape)

        scalar_scaled = scalar_scaler.transform(self.scalar_raw)
        target_scaled = target_scaler.transform(self.target_raw)

        self.sensor = torch.tensor(sensor_scaled, dtype=torch.float32)
        self.scalar = torch.tensor(scalar_scaled, dtype=torch.float32)
        self.target = torch.tensor(target_scaled, dtype=torch.float32)

    def __len__(self):
        return len(self.target)

    def __getitem__(self, index):
        return self.sensor[index], self.scalar[index], self.target[index]