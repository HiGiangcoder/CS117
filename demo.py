# demo.py

from __future__ import annotations

import argparse
import time

import numpy as np

from generator.simulator import simulate_session


def format_recommendation(row) -> str:
    if row["current_moisture"] <= 12.0:
        return "Hạt đã đủ khô, có thể kết thúc phơi."

    if row["remaining_turn_time"] <= 0.0:
        return "Nên đảo cà phê ngay."

    if row["remaining_turn_time"] <= 15.0:
        return "Sắp đến thời điểm đảo cà phê."

    return "Tiếp tục phơi, chưa cần đảo."


def run_demo(steps: int, seed: int, delay: float):
    rng = np.random.default_rng(seed)

    df = simulate_session(
        session_id=0,
        rng=rng,
        max_steps=steps,
    )

    print("=" * 72)
    print("COFFEE DRYING SIMULATOR DEMO")
    print("=" * 72)
    print("Mỗi dòng tương ứng với một bước mô phỏng cách nhau 15 phút.")
    print("Demo này kiểm tra generator trước khi train RNN.")
    print("=" * 72)

    for _, row in df.iterrows():
        print()
        print(f"Drying time          : {row['drying_time']:>7.0f} min")
        print(f"Elapsed turn time    : {row['elapsed_turn_time']:>7.0f} min")
        print(f"Temperature          : {row['temperature']:>7.2f} °C")
        print(f"Air humidity         : {row['air_humidity']:>7.2f} %")
        print(f"Ventilation          : {row['ventilation']:>7.2f} m/s")
        print(f"Layer thickness      : {row['coffee_layer_thickness']:>7.2f} cm")
        print(f"Previous moisture    : {row['previous_moisture']:>7.2f} %")
        print(f"Current moisture     : {row['current_moisture']:>7.2f} %")
        print(f"Remaining turn time  : {row['remaining_turn_time']:>7.2f} min")
        print(f"Recommendation       : {format_recommendation(row)}")
        print("-" * 72)

        if delay > 0:
            time.sleep(delay)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--steps",
        type=int,
        default=20,
        help="Number of simulation steps to display.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )

    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Delay between steps in seconds.",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    run_demo(
        steps=args.steps,
        seed=args.seed,
        delay=args.delay,
    )