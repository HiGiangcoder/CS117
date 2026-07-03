# plot_dataset.py

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_column(group, x_col: str, y_col: str, output_path: Path):
    plt.figure()
    plt.plot(group[x_col], group[y_col])
    plt.xlabel(x_col)
    plt.ylabel(y_col)
    plt.title(f"{y_col} over {x_col}")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--csv",
        default="data/full.csv",
    )

    parser.add_argument(
        "--session_id",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--output_dir",
        default="figures",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    csv_path = Path(args.csv)

    if not csv_path.exists():
        raise FileNotFoundError(
            f"CSV not found: {csv_path}\n"
            "Run: python -m generator.generate_dataset"
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)

    df = pd.read_csv(csv_path)

    group = df[df["session_id"] == args.session_id].copy()

    if group.empty:
        raise ValueError(f"session_id={args.session_id} not found.")

    group = group.sort_values("drying_time").reset_index(drop=True)

    plot_column(
        group,
        x_col="drying_time",
        y_col="temperature",
        output_path=output_dir / f"session_{args.session_id}_temperature.png",
    )

    plot_column(
        group,
        x_col="drying_time",
        y_col="air_humidity",
        output_path=output_dir / f"session_{args.session_id}_humidity.png",
    )

    plot_column(
        group,
        x_col="drying_time",
        y_col="current_moisture",
        output_path=output_dir / f"session_{args.session_id}_moisture.png",
    )

    plot_column(
        group,
        x_col="drying_time",
        y_col="remaining_turn_time",
        output_path=output_dir / f"session_{args.session_id}_remaining_turn.png",
    )

    print(f"Saved plots to {output_dir.resolve()}")


if __name__ == "__main__":
    main()