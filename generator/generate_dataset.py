# generator/generate_dataset.py

from __future__ import annotations

from pathlib import Path

import numpy as np

from generator import config
from generator.simulator import simulate_dataset


def split_by_session(
    df,
    train_ratio: float = 0.70,
    validation_ratio: float = 0.15,
    seed: int = config.RANDOM_SEED,
):
    rng = np.random.default_rng(seed)

    session_ids = df["session_id"].unique()
    rng.shuffle(session_ids)

    n_sessions = len(session_ids)

    n_train = int(n_sessions * train_ratio)
    n_validation = int(n_sessions * validation_ratio)

    train_ids = session_ids[:n_train]
    validation_ids = session_ids[n_train : n_train + n_validation]
    test_ids = session_ids[n_train + n_validation :]

    train_df = df[df["session_id"].isin(train_ids)].reset_index(drop=True)
    validation_df = df[df["session_id"].isin(validation_ids)].reset_index(drop=True)
    test_df = df[df["session_id"].isin(test_ids)].reset_index(drop=True)

    return train_df, validation_df, test_df


def main():
    output_dir = Path("data")
    output_dir.mkdir(exist_ok=True)

    df = simulate_dataset(
        num_sessions=config.DEFAULT_NUM_SESSIONS,
        seed=config.RANDOM_SEED,
    )

    train_df, validation_df, test_df = split_by_session(df)

    df.to_csv(output_dir / "full.csv", index=False)
    train_df.to_csv(output_dir / "train.csv", index=False)
    validation_df.to_csv(output_dir / "validation.csv", index=False)
    test_df.to_csv(output_dir / "test.csv", index=False)

    print("Generated dataset")
    print(f"full       : {len(df)} rows")
    print(f"train      : {len(train_df)} rows")
    print(f"validation : {len(validation_df)} rows")
    print(f"test       : {len(test_df)} rows")


if __name__ == "__main__":
    main()