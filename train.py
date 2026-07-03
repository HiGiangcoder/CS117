# train.py

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset.dataset import CoffeeDryingWindowDataset, FEATURE_COLUMNS, TARGET_COLUMNS
from models.gru import GRURegressor


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()

    total_loss = 0.0

    for x, y in tqdm(dataloader, desc="Training", leave=False):
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad()

        pred = model(x)
        loss = criterion(pred, y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)

    return total_loss / len(dataloader.dataset)


@torch.no_grad()
def evaluate_loss(model, dataloader, criterion, device):
    model.eval()

    total_loss = 0.0

    for x, y in tqdm(dataloader, desc="Validation", leave=False):
        x = x.to(device)
        y = y.to(device)

        pred = model(x)
        loss = criterion(pred, y)

        total_loss += loss.item() * x.size(0)

    return total_loss / len(dataloader.dataset)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--train_csv", default="data/train.csv")
    parser.add_argument("--valid_csv", default="data/validation.csv")
    parser.add_argument("--checkpoint", default="checkpoints/best_gru.pt")

    parser.add_argument("--window_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)

    parser.add_argument("--hidden_size", type=int, default=64)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)

    return parser.parse_args()


def main():
    args = parse_args()

    train_csv = Path(args.train_csv)
    valid_csv = Path(args.valid_csv)

    if not train_csv.exists() or not valid_csv.exists():
        raise FileNotFoundError(
            "Dataset not found. Run this first:\n"
            "python -m generator.generate_dataset"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_dataset = CoffeeDryingWindowDataset(
        csv_path=train_csv,
        window_size=args.window_size,
        fit_scalers=True,
    )

    valid_dataset = CoffeeDryingWindowDataset(
        csv_path=valid_csv,
        window_size=args.window_size,
        feature_scaler=train_dataset.feature_scaler,
        target_scaler=train_dataset.target_scaler,
        fit_scalers=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=args.batch_size,
        shuffle=False,
    )

    model = GRURegressor(
        input_size=len(FEATURE_COLUMNS),
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
        output_size=len(TARGET_COLUMNS),
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    checkpoint_path = Path(args.checkpoint)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    best_valid_loss = float("inf")

    print(f"Device: {device}")
    print(f"Train samples: {len(train_dataset)}")
    print(f"Valid samples: {len(valid_dataset)}")
    print()

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )

        valid_loss = evaluate_loss(
            model=model,
            dataloader=valid_loader,
            criterion=criterion,
            device=device,
        )

        print(
            f"Epoch {epoch:03d} | "
            f"train_loss={train_loss:.6f} | "
            f"valid_loss={valid_loss:.6f}"
        )

        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "feature_scaler": train_dataset.feature_scaler,
                    "target_scaler": train_dataset.target_scaler,
                    "feature_columns": FEATURE_COLUMNS,
                    "target_columns": TARGET_COLUMNS,
                    "window_size": args.window_size,
                    "model_config": {
                        "input_size": len(FEATURE_COLUMNS),
                        "hidden_size": args.hidden_size,
                        "num_layers": args.num_layers,
                        "dropout": args.dropout,
                        "output_size": len(TARGET_COLUMNS),
                    },
                    "best_valid_loss": best_valid_loss,
                },
                checkpoint_path,
            )

            print(f"Saved best checkpoint to {checkpoint_path}")

    print()
    print("Training finished.")
    print(f"Best validation loss: {best_valid_loss:.6f}")


if __name__ == "__main__":
    main()