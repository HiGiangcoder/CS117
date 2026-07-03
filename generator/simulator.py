# generator/simulator.py

from __future__ import annotations

import numpy as np
import pandas as pd

from generator import config
from generator.weather import get_weather
from generator.drying import (
    calculate_drying_rate,
    update_moisture,
    calculate_turn_interval,
    calculate_remaining_turn,
)


DATASET_COLUMNS = [
    "session_id",
    "drying_time",
    "elapsed_turn_time",
    "temperature",
    "air_humidity",
    "ventilation",
    "coffee_layer_thickness",
    "previous_moisture",
    "current_moisture",
    "remaining_turn_time",
]


def simulate_session(
    session_id: int,
    rng: np.random.Generator,
    max_steps: int = 500,
) -> pd.DataFrame:
    initial_moisture = float(
        rng.uniform(
            config.INITIAL_MOISTURE_MIN,
            config.INITIAL_MOISTURE_MAX,
        )
    )

    layer_thickness = float(
        rng.uniform(
            config.LAYER_THICKNESS_MIN,
            config.LAYER_THICKNESS_MAX,
        )
    )

    drying_time = 0.0
    elapsed_turn_time = 0.0
    previous_moisture = initial_moisture

    rows = []

    for _ in range(max_steps):
        weather = get_weather(
            drying_time=drying_time,
            rng=rng,
        )

        drying_rate = calculate_drying_rate(
            temperature=weather["temperature"],
            air_humidity=weather["air_humidity"],
            ventilation=weather["ventilation"],
            coffee_layer_thickness=layer_thickness,
            previous_moisture=previous_moisture,
        )

        current_moisture = update_moisture(
            previous_moisture=previous_moisture,
            drying_rate=drying_rate,
            initial_moisture=initial_moisture,
            rng=rng,
        )

        turn_interval = calculate_turn_interval(drying_rate)

        remaining_turn_time = calculate_remaining_turn(
            elapsed_turn_time=elapsed_turn_time,
            turn_interval=turn_interval,
        )

        rows.append(
            {
                "session_id": session_id,
                "drying_time": round(drying_time, 3),
                "elapsed_turn_time": round(elapsed_turn_time, 3),
                "temperature": weather["temperature"],
                "air_humidity": weather["air_humidity"],
                "ventilation": weather["ventilation"],
                "coffee_layer_thickness": round(layer_thickness, 3),
                "previous_moisture": round(previous_moisture, 3),
                "current_moisture": round(current_moisture, 3),
                "remaining_turn_time": round(remaining_turn_time, 3),
            }
        )

        if current_moisture <= config.FINAL_MOISTURE:
            break

        if remaining_turn_time <= 0.0:
            elapsed_turn_time = 0.0
        else:
            elapsed_turn_time += config.TIME_STEP_MINUTES

        previous_moisture = current_moisture
        drying_time += config.TIME_STEP_MINUTES

    return pd.DataFrame(rows, columns=DATASET_COLUMNS)


def simulate_dataset(
    num_sessions: int = config.DEFAULT_NUM_SESSIONS,
    seed: int = config.RANDOM_SEED,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sessions = []

    for session_id in range(num_sessions):
        df_session = simulate_session(
            session_id=session_id,
            rng=rng,
        )
        sessions.append(df_session)

    return pd.concat(sessions, ignore_index=True)