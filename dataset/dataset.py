# dataset/dataset.py

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

from dataset.sliding_window import build_sliding_windows


FEATURE_COLUMNS = [
    "drying_time",
    "elapsed_turn_time",
    "temperature",
    "air_humidity",
    "ventilation",
    "coffee_layer_thickness",
    "previous_moisture",
]

TARGET_COLUMNS = [
    "current_moisture",
    "remaining_turn_time",
]


class CoffeeDryingWindowDataset(Dataset):
    def __init__(
        self,
        csv_path: str | Path,
        window_size: int = 8,
        feature_scaler: StandardScaler | None = None,
        target_scaler: StandardScaler | None = None,
        fit_scalers: bool = False,
    ):
        self.csv_path = Path(csv_path)
        self.window_size = window_size

        if not self.csv_path.exists():
            raise FileNotFoundError(f"CSV file not found: {self.csv_path}")

        df = pd.read_csv(self.csv_path)

        self.x_raw, self.y_raw, self.meta = build_sliding_windows(
            df=df,
            feature_columns=FEATURE_COLUMNS,
            target_columns=TARGET_COLUMNS,
            window_size=window_size,
        )

        num_features = self.x_raw.shape[-1]

        if feature_scaler is None:
            feature_scaler = StandardScaler()

        if target_scaler is None:
            target_scaler = StandardScaler()

        if fit_scalers:
            feature_scaler.fit(self.x_raw.reshape(-1, num_features))
            target_scaler.fit(self.y_raw)

        self.feature_scaler = feature_scaler
        self.target_scaler = target_scaler

        x_scaled = feature_scaler.transform(
            self.x_raw.reshape(-1, num_features)
        ).reshape(self.x_raw.shape)

        y_scaled = target_scaler.transform(self.y_raw)

        self.x = torch.tensor(x_scaled, dtype=torch.float32)
        self.y = torch.tensor(y_scaled, dtype=torch.float32)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, index):
        return self.x[index], self.y[index]