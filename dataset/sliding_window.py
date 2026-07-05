# dataset/sliding_window.py

from __future__ import annotations

import numpy as np
import pandas as pd


SENSOR_COLUMNS = [
    "air_humidity",
    "temperature",
    "ventilation",
]

SCALAR_COLUMNS = [
    "historical_bean_moisture",
    "coffee_layer_thickness",
    "previous_turn_time",
    "prediction_time",
]

TARGET_COLUMNS = [
    "current_moisture",
    "remaining_turn_time",
]


def add_report_scalar_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert compact CSV columns into report-level scalar input columns.

    CSV hiện tại:
        previous_moisture
        drying_time
        elapsed_turn_time

    Input đúng theo report:
        historical_bean_moisture
        previous_turn_time
        prediction_time

    Tất cả time values là duration tính bằng phút.
    """

    df = df.copy()

    df["historical_bean_moisture"] = df["previous_moisture"]
    df["prediction_time"] = df["drying_time"]
    df["previous_turn_time"] = df["drying_time"] - df["elapsed_turn_time"]

    return df


def build_model_inputs(
    df: pd.DataFrame,
    window_size: int,
):
    """
    Build two-input samples.

    Với target row i:

        sensor_sequence =
            environmental rows [i-window_size+1, ..., i]

        scalar_features =
            scalar values tại row i

        target =
            current_moisture, remaining_turn_time tại row i

    Sensor time-series chỉ có 3 feature:
        air_humidity, temperature, ventilation

    Scalar input có 4 feature:
        historical_bean_moisture
        coffee_layer_thickness
        previous_turn_time
        prediction_time
    """

    df = add_report_scalar_columns(df)

    sensor_list = []
    scalar_list = []
    target_list = []
    meta_list = []

    for session_id, group in df.groupby("session_id"):
        group = group.sort_values("drying_time").reset_index(drop=True)

        if len(group) < window_size:
            continue

        sensor_values = group[SENSOR_COLUMNS].to_numpy(dtype=np.float32)
        scalar_values = group[SCALAR_COLUMNS].to_numpy(dtype=np.float32)
        target_values = group[TARGET_COLUMNS].to_numpy(dtype=np.float32)

        for target_idx in range(window_size - 1, len(group)):
            start_idx = target_idx - window_size + 1

            sensor_sequence = sensor_values[start_idx : target_idx + 1]
            scalar_features = scalar_values[target_idx]
            target = target_values[target_idx]

            sensor_list.append(sensor_sequence)
            scalar_list.append(scalar_features)
            target_list.append(target)

            meta_list.append(
                {
                    "session_id": int(session_id),
                    "target_index": int(target_idx),
                    "prediction_time": float(group.loc[target_idx, "drying_time"]),
                }
            )

    if len(sensor_list) == 0:
        raise ValueError(
            "No model inputs were created. "
            "Try reducing window_size or generating more data."
        )

    sensor_sequences = np.stack(sensor_list)
    scalar_features = np.stack(scalar_list)
    targets = np.stack(target_list)

    return sensor_sequences, scalar_features, targets, meta_list