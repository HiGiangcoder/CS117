# predict.py

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from models.gru import GRURegressor


REQUIRED_SCALAR_KEYS = [
    "historical_bean_moisture",
    "coffee_layer_thickness",
    "previous_turn_time",
    "prediction_time",
]

REQUIRED_SENSOR_KEYS = [
    "air_humidity",
    "temperature",
    "ventilation",
]


def load_checkpoint(path: str | Path, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def validate_report_input(report_input: dict, window_size: int):
    for key in REQUIRED_SCALAR_KEYS:
        if key not in report_input:
            raise ValueError(f"Missing scalar input: {key}")

    if "environmental_sensor_time_series" not in report_input:
        raise ValueError("Missing input: environmental_sensor_time_series")

    sensor_series = report_input["environmental_sensor_time_series"]

    if not isinstance(sensor_series, list):
        raise TypeError("environmental_sensor_time_series must be a list.")

    if len(sensor_series) < window_size:
        raise ValueError(
            f"environmental_sensor_time_series must contain at least "
            f"{window_size} records. Got {len(sensor_series)}."
        )

    for i, record in enumerate(sensor_series):
        for key in REQUIRED_SENSOR_KEYS:
            if key not in record:
                raise ValueError(f"Missing sensor key at index {i}: {key}")


def report_input_to_tensors(
    report_input: dict,
    checkpoint: dict,
    device,
):
    window_size = checkpoint["window_size"]
    sensor_columns = checkpoint["sensor_columns"]
    scalar_columns = checkpoint["scalar_columns"]

    validate_report_input(
        report_input=report_input,
        window_size=window_size,
    )

    sensor_series = report_input["environmental_sensor_time_series"]

    # Model dùng fixed window, nên lấy window_size record gần nhất.
    recent_sensor_series = sensor_series[-window_size:]

    sensor_raw = np.array(
        [
            [float(record[column]) for column in sensor_columns]
            for record in recent_sensor_series
        ],
        dtype=np.float32,
    )

    scalar_raw = np.array(
        [
            [float(report_input[column]) for column in scalar_columns]
        ],
        dtype=np.float32,
    )

    sensor_scaled = checkpoint["sensor_scaler"].transform(
        sensor_raw.reshape(-1, len(sensor_columns))
    ).reshape(1, window_size, len(sensor_columns))

    scalar_scaled = checkpoint["scalar_scaler"].transform(scalar_raw)

    sensor_tensor = torch.tensor(
        sensor_scaled,
        dtype=torch.float32,
    ).to(device)

    scalar_tensor = torch.tensor(
        scalar_scaled,
        dtype=torch.float32,
    ).to(device)

    return sensor_tensor, scalar_tensor


@torch.no_grad()
def predict_from_report_input(
    model: GRURegressor,
    checkpoint: dict,
    report_input: dict,
    device,
):
    sensor_tensor, scalar_tensor = report_input_to_tensors(
        report_input=report_input,
        checkpoint=checkpoint,
        device=device,
    )

    model.eval()

    pred_scaled = model(
        sensor_tensor,
        scalar_tensor,
    ).cpu().numpy()

    pred = checkpoint["target_scaler"].inverse_transform(pred_scaled)[0]

    return {
        "current_moisture": float(pred[0]),
        "remaining_turn_time": float(pred[1]),
    }


def choose_session(
    df: pd.DataFrame,
    window_size: int,
    session_id: int | None,
):
    if session_id is not None:
        group = df[df["session_id"] == session_id].copy()

        if group.empty:
            raise ValueError(f"session_id={session_id} not found.")

        if len(group) < window_size:
            raise ValueError(
                f"session_id={session_id} has only {len(group)} rows, "
                f"but window_size={window_size}."
            )

        return group.sort_values("drying_time").reset_index(drop=True)

    for _, group in df.groupby("session_id"):
        group = group.sort_values("drying_time").reset_index(drop=True)

        if len(group) >= window_size:
            return group

    raise ValueError("No valid session found.")


def build_report_input_from_csv(
    csv_path: str | Path,
    window_size: int,
    session_id: int | None,
    target_index: int,
):
    """
    Hàm này chỉ dùng để demo từ CSV.

    Input thật của predict vẫn là report_input dictionary.
    """

    df = pd.read_csv(csv_path)

    group = choose_session(
        df=df,
        window_size=window_size,
        session_id=session_id,
    )

    if target_index < 0:
        target_index = len(group) + target_index

    if target_index < window_size - 1:
        raise ValueError(
            f"target_index must be >= window_size - 1. "
            f"Got target_index={target_index}, window_size={window_size}."
        )

    if target_index >= len(group):
        raise ValueError(
            f"target_index={target_index} is out of range."
        )

    current_row = group.iloc[target_index]

    window_df = group.iloc[
        target_index - window_size + 1 : target_index + 1
    ]

    report_input = {
        "historical_bean_moisture": float(
            current_row["previous_moisture"]
        ),
        "coffee_layer_thickness": float(
            current_row["coffee_layer_thickness"]
        ),
        "previous_turn_time": float(
            current_row["drying_time"]
            - current_row["elapsed_turn_time"]
        ),
        "prediction_time": float(
            current_row["drying_time"]
        ),
        "environmental_sensor_time_series": [
            {
                "air_humidity": float(row["air_humidity"]),
                "temperature": float(row["temperature"]),
                "ventilation": float(row["ventilation"]),
            }
            for _, row in window_df.iterrows()
        ],
    }

    ground_truth = {
        "current_moisture": float(current_row["current_moisture"]),
        "remaining_turn_time": float(current_row["remaining_turn_time"]),
    }

    return report_input, ground_truth, int(current_row["session_id"])


def make_recommendation(
    predicted_current_moisture: float,
    predicted_remaining_turn_time: float,
) -> str:
    if predicted_current_moisture <= 12.0:
        return "Hạt đã đủ khô, có thể kết thúc quá trình phơi."

    if predicted_remaining_turn_time <= 0.0:
        return "Nên đảo cà phê ngay."

    if predicted_remaining_turn_time <= 15.0:
        return "Sắp đến thời điểm đảo cà phê."

    return "Tiếp tục phơi, chưa cần đảo."


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        default="checkpoints/best_gru.pt",
    )

    parser.add_argument(
        "--input_json",
        default=None,
        help="Path to report-level JSON input.",
    )

    parser.add_argument(
        "--csv",
        default="data/test.csv",
    )

    parser.add_argument(
        "--session_id",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--target_index",
        type=int,
        default=-1,
    )

    return parser.parse_args()


def main():
    args = parse_args()

    checkpoint_path = Path(args.checkpoint)

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}\n"
            "Run: python train.py"
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint = load_checkpoint(
        checkpoint_path,
        device,
    )

    model = GRURegressor(
        **checkpoint["model_config"]
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    ground_truth = None
    session_id = None

    if args.input_json is not None:
        with open(args.input_json, "r", encoding="utf-8") as f:
            report_input = json.load(f)
    else:
        report_input, ground_truth, session_id = build_report_input_from_csv(
            csv_path=args.csv,
            window_size=checkpoint["window_size"],
            session_id=args.session_id,
            target_index=args.target_index,
        )

    prediction = predict_from_report_input(
        model=model,
        checkpoint=checkpoint,
        report_input=report_input,
        device=device,
    )

    print("=" * 72)
    print("REPORT-ALIGNED GRU PREDICTION")
    print("=" * 72)

    if session_id is not None:
        print(f"Session ID: {session_id}")
        print()

    print("Scalar input")
    print("-" * 72)
    print(
        f"Historical bean moisture : "
        f"{report_input['historical_bean_moisture']:.3f} %"
    )
    print(
        f"Coffee layer thickness   : "
        f"{report_input['coffee_layer_thickness']:.3f} cm"
    )
    print(
        f"Previous turn time       : "
        f"{report_input['previous_turn_time']:.3f} min"
    )
    print(
        f"Prediction time          : "
        f"{report_input['prediction_time']:.3f} min"
    )

    print()
    print("Environmental sensor time-series")
    print("-" * 72)
    print(
        "Features: air_humidity, temperature, ventilation | "
        f"Length: {len(report_input['environmental_sensor_time_series'])}"
    )

    print()
    print("Prediction")
    print("-" * 72)
    print(
        f"Predicted current moisture  : "
        f"{prediction['current_moisture']:.3f} %"
    )
    print(
        f"Predicted remaining turn    : "
        f"{prediction['remaining_turn_time']:.3f} min"
    )

    if ground_truth is not None:
        print()
        print("Ground truth from CSV")
        print("-" * 72)
        print(
            f"Actual current moisture     : "
            f"{ground_truth['current_moisture']:.3f} %"
        )
        print(
            f"Actual remaining turn       : "
            f"{ground_truth['remaining_turn_time']:.3f} min"
        )

        print()
        print("Absolute error")
        print("-" * 72)
        print(
            f"Moisture error              : "
            f"{abs(prediction['current_moisture'] - ground_truth['current_moisture']):.3f} %"
        )
        print(
            f"Turn time error             : "
            f"{abs(prediction['remaining_turn_time'] - ground_truth['remaining_turn_time']):.3f} min"
        )

    print()
    print("Recommendation")
    print("-" * 72)
    print(
        make_recommendation(
            predicted_current_moisture=prediction["current_moisture"],
            predicted_remaining_turn_time=prediction["remaining_turn_time"],
        )
    )

    print("=" * 72)


if __name__ == "__main__":
    main()