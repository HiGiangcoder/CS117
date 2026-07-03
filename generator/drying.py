# generator/drying.py

from __future__ import annotations

import numpy as np

from generator import config


def _clip(value: float, lower: float, upper: float) -> float:
    return float(max(lower, min(upper, value)))


def calculate_drying_rate(
    temperature: float,
    air_humidity: float,
    ventilation: float,
    coffee_layer_thickness: float,
    previous_moisture: float,
) -> float:
    """
    Drying rate unit:
        moisture percentage points / 15 minutes
    """

    temperature_factor = temperature / 35.0
    humidity_factor = 1.0 - air_humidity / 120.0
    ventilation_factor = 1.0 + ventilation / 10.0
    layer_factor = 4.0 / coffee_layer_thickness
    moisture_factor = 0.5 + previous_moisture / 100.0

    rate = (
        config.DRYING_CONSTANT
        * temperature_factor
        * humidity_factor
        * ventilation_factor
        * layer_factor
        * moisture_factor
    )

    return round(_clip(rate, 0.02, 1.5), 5)


def update_moisture(
    previous_moisture: float,
    drying_rate: float,
    initial_moisture: float,
    rng: np.random.Generator,
) -> float:
    """
    Moisture decreases non-linearly.
    Near the final moisture threshold, drying becomes slower,
    but it does not completely stop.
    """

    ratio = (
        (previous_moisture - config.FINAL_MOISTURE)
        / max(initial_moisture - config.FINAL_MOISTURE, 1e-6)
    )

    ratio = _clip(ratio, 0.0, 1.0)

    slowing_factor = 0.35 + 0.65 * ratio

    noise = rng.normal(0.0, config.SENSOR_NOISE_STD)

    current_moisture = previous_moisture - drying_rate * slowing_factor + noise
    current_moisture = max(current_moisture, config.FINAL_MOISTURE)

    return round(current_moisture, 3)


def calculate_turn_interval(drying_rate: float) -> float:
    """
    Faster drying => shorter turn interval.
    Slower drying => longer turn interval.
    """

    interval = 120.0 / (1.0 + 4.0 * drying_rate)
    interval = _clip(
        interval,
        config.MIN_TURN_INTERVAL,
        config.MAX_TURN_INTERVAL,
    )

    return round(interval, 3)


def calculate_remaining_turn(
    elapsed_turn_time: float,
    turn_interval: float,
) -> float:
    remaining = max(turn_interval - elapsed_turn_time, 0.0)
    return round(remaining, 3)