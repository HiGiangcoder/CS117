# dataset/sliding_window.py

from __future__ import annotations

import numpy as np
import pandas as pd


def build_sliding_windows(
    df: pd.DataFrame,
    feature_columns: list[str],
    target_columns: list[str],
    window_size: int,
):
    """
    Build sliding-window samples for RNN/GRU.

    For each session:
        X = rows [t-window_size, ..., t-1]
        y = row t

    This matches the report idea:
        historical time-series -> prediction at the next timestamp
    """

    x_list = []
    y_list = []
    meta_list = []

    for session_id, group in df.groupby("session_id"):
        group = group.sort_values("drying_time").reset_index(drop=True)

        features = group[feature_columns].to_numpy(dtype=np.float32)
        targets = group[target_columns].to_numpy(dtype=np.float32)

        if len(group) <= window_size:
            continue

        for end_idx in range(window_size, len(group)):
            start_idx = end_idx - window_size

            x_window = features[start_idx:end_idx]
            y_target = targets[end_idx]

            x_list.append(x_window)
            y_list.append(y_target)

            meta_list.append(
                {
                    "session_id": int(session_id),
                    "drying_time": float(group.loc[end_idx, "drying_time"]),
                }
            )

    if len(x_list) == 0:
        raise ValueError(
            "No sliding windows were created. "
            "Try reducing window_size or generating more data."
        )

    x = np.stack(x_list)
    y = np.stack(y_list)

    return x, y, meta_list