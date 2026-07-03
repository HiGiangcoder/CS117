# predict.py

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from models.gru import GRURegressor


def load_checkpoint(path: str | Path, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def choose_session(df: pd.DataFrame, window_size: int, session_id: int | None):
    if session_id is not None:
        group = df[df["session_id"] == session_id].copy()

        if group.empty:
            raise ValueError(f"session_id={session_id} not found in CSV.")

        if len(group) <= window_size:
            raise ValueError(
                f"session_id={session_id} has only {len(group)} rows, "
                f"but window_size={window_size}."
            )

        return group.sort_values("drying_time").reset_index(drop=True)

    for sid, group in df.groupby("session_id"):
        group = group.sort_values("drying_time").reset_index(drop=True)

        if len(group) > window_size:
            return group

    raise ValueError("No valid session found for prediction.")


def make_recommendation(
    predicted_moisture: float,
    predicted_remaining_turn_time: float,
) -> str:
    if predicted_moisture <= 12.0:
        return "Hạt đã đủ khô, có thể kết thúc quá trình phơi."

    if predicted_remaining_turn_time <= 0.0:
        return "Nên đảo cà phê ngay."

    if predicted_remaining_turn_time <= 15.0:
        return "Sắp đến thời điểm đảo cà phê."

    return "Tiếp tục phơi, chưa cần đảo."


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--csv",
        default="data/test.csv",
        help="CSV file used for prediction demo.",
    )

    parser.add_argument(
        "--checkpoint",
        default="checkpoints/best_gru.pt",
        help="Path to trained GRU checkpoint.",
    )

    parser.add_argument(
        "--session_id",
        type=int,
        default=None,
        help="Session ID to use. If omitted, the first valid session is used.",
    )

    parser.add_argument(
        "--target_index",
        type=int,
        default=-1,
        help=(
            "Target row index to predict. "
            "The model uses the previous window_size rows to predict this row."
        ),
    )

    return parser.parse_args()


def main():
    args = parse_args()

    csv_path = Path(args.csv)
    checkpoint_path = Path(args.checkpoint)

    if not csv_path.exists():
        raise FileNotFoundError(
            f"CSV not found: {csv_path}\n"
            "Run: python -m generator.generate_dataset"
        )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}\n"
            "Run: python train.py"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = load_checkpoint(checkpoint_path, device)

    feature_columns = checkpoint["feature_columns"]
    target_columns = checkpoint["target_columns"]
    window_size = checkpoint["window_size"]

    df = pd.read_csv(csv_path)

    group = choose_session(
        df=df,
        window_size=window_size,
        session_id=args.session_id,
    )

    target_index = args.target_index

    if target_index < 0:
        target_index = len(group) + target_index

    if target_index < window_size:
        raise ValueError(
            f"target_index must be >= window_size. "
            f"Got target_index={target_index}, window_size={window_size}."
        )

    if target_index >= len(group):
        raise ValueError(
            f"target_index={target_index} is out of range for session length {len(group)}."
        )

    window_df = group.iloc[target_index - window_size : target_index]
    actual_row = group.iloc[target_index]

    x_raw = window_df[feature_columns].to_numpy(dtype=np.float32)

    num_features = x_raw.shape[-1]

    x_scaled = checkpoint["feature_scaler"].transform(
        x_raw.reshape(-1, num_features)
    ).reshape(1, window_size, num_features)

    x_tensor = torch.tensor(x_scaled, dtype=torch.float32).to(device)

    model = GRURegressor(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with torch.no_grad():
        pred_scaled = model(x_tensor).cpu().numpy()

    pred = checkpoint["target_scaler"].inverse_transform(pred_scaled)[0]

    predicted_moisture = float(pred[0])
    predicted_remaining_turn_time = float(pred[1])

    actual_moisture = float(actual_row["current_moisture"])
    actual_remaining_turn_time = float(actual_row["remaining_turn_time"])

    last_observed = window_df.iloc[-1]

    print("=" * 72)
    print("GRU INFERENCE DEMO")
    print("=" * 72)

    print("Latest observed input")
    print("-" * 72)
    print(f"Session ID             : {int(actual_row['session_id'])}")
    print(f"Drying time            : {last_observed['drying_time']:.0f} min")
    print(f"Elapsed turn time      : {last_observed['elapsed_turn_time']:.0f} min")
    print(f"Temperature            : {last_observed['temperature']:.2f} °C")
    print(f"Air humidity           : {last_observed['air_humidity']:.2f} %")
    print(f"Ventilation            : {last_observed['ventilation']:.2f} m/s")
    print(f"Layer thickness        : {last_observed['coffee_layer_thickness']:.2f} cm")
    print(f"Previous moisture      : {last_observed['previous_moisture']:.2f} %")

    print()
    print("Prediction")
    print("-" * 72)
    print(f"Predicted moisture     : {predicted_moisture:.3f} %")
    print(f"Predicted turn time    : {predicted_remaining_turn_time:.3f} min")

    print()
    print("Ground truth in CSV")
    print("-" * 72)
    print(f"Actual moisture        : {actual_moisture:.3f} %")
    print(f"Actual turn time       : {actual_remaining_turn_time:.3f} min")

    print()
    print("Absolute error")
    print("-" * 72)
    print(f"Moisture error         : {abs(predicted_moisture - actual_moisture):.3f} %")
    print(
        f"Turn time error        : "
        f"{abs(predicted_remaining_turn_time - actual_remaining_turn_time):.3f} min"
    )

    print()
    print("Recommendation")
    print("-" * 72)
    print(make_recommendation(predicted_moisture, predicted_remaining_turn_time))

    print("=" * 72)


if __name__ == "__main__":
    main()