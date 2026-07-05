# evaluate.py

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset.dataset import CoffeeDryingWindowDataset
from dataset.sliding_window import SENSOR_COLUMNS, SCALAR_COLUMNS, TARGET_COLUMNS
from models.gru import GRURegressor


def load_checkpoint(path: str | Path, device):
    """
    Compatible with different PyTorch versions.
    """

    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


@torch.no_grad()
def predict(model, dataloader, device):
    model.eval()

    preds = []
    targets = []

    for sensor_sequence, scalar_features, target in dataloader:
        sensor_sequence = sensor_sequence.to(device)
        scalar_features = scalar_features.to(device)

        pred = model(sensor_sequence, scalar_features).cpu().numpy()

        preds.append(pred)
        targets.append(target.numpy())

    preds = np.concatenate(preds, axis=0)
    targets = np.concatenate(targets, axis=0)

    return preds, targets


def mae(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))


def rmse(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--test_csv", default="data/test.csv")
    parser.add_argument("--checkpoint", default="checkpoints/best_gru.pt")
    parser.add_argument("--batch_size", type=int, default=128)

    return parser.parse_args()


def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint_path = Path(args.checkpoint)

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            "Checkpoint not found. Run training first:\n"
            "python train.py"
        )

    checkpoint = load_checkpoint(checkpoint_path, device)

    test_dataset = CoffeeDryingWindowDataset(
        csv_path=args.test_csv,
        window_size=checkpoint["window_size"],
        sensor_scaler=checkpoint["sensor_scaler"],
        scalar_scaler=checkpoint["scalar_scaler"],
        target_scaler=checkpoint["target_scaler"],
        fit_scalers=False,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
    )
    model = GRURegressor(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    pred_scaled, target_scaled = predict(
        model=model,
        dataloader=test_loader,
        device=device,
    )

    pred = checkpoint["target_scaler"].inverse_transform(pred_scaled)
    target = checkpoint["target_scaler"].inverse_transform(target_scaled)

    moisture_true = target[:, 0]
    moisture_pred = pred[:, 0]

    turn_true = target[:, 1]
    turn_pred = pred[:, 1]

    print("=" * 72)
    print("Evaluation on test set")
    print("=" * 72)

    print(f"Samples: {len(test_dataset)}")
    print()

    print("Current Moisture Prediction")
    print(f"MAE  : {mae(moisture_true, moisture_pred):.4f} %")
    print(f"RMSE : {rmse(moisture_true, moisture_pred):.4f} %")
    print()

    print("Remaining Turn Time Prediction")
    print(f"MAE  : {mae(turn_true, turn_pred):.4f} minutes")
    print(f"RMSE : {rmse(turn_true, turn_pred):.4f} minutes")
    print("=" * 72)


if __name__ == "__main__":
    main()