# generator/weather.py

from __future__ import annotations

import math
import numpy as np

from generator import config


def _clip(value: float, lower: float, upper: float) -> float:
    return float(max(lower, min(upper, value)))


def get_weather(drying_time: float, rng: np.random.Generator) -> dict:
    """
    Generate weather at current drying_time.

    Output:
        temperature: Celsius
        air_humidity: %
        ventilation: m/s
    """

    active_minutes = (config.WORK_END_HOUR - config.WORK_START_HOUR) * 60
    minute_in_active_day = drying_time % active_minutes

    hour = config.WORK_START_HOUR + minute_in_active_day / 60.0

    daylight_phase = math.sin(
        math.pi
        * (hour - config.WORK_START_HOUR)
        / (config.WORK_END_HOUR - config.WORK_START_HOUR)
    )

    daylight_phase = max(0.0, daylight_phase)

    temperature_target = 24.0 + 12.0 * daylight_phase
    humidity_target = 88.0 - 38.0 * daylight_phase
    ventilation_target = 1.4 + 1.4 * daylight_phase

    temperature = temperature_target + rng.normal(0.0, 0.8)
    air_humidity = humidity_target + rng.normal(0.0, 2.5)
    ventilation = ventilation_target + rng.normal(0.0, 0.25)

    return {
        "temperature": round(_clip(temperature, 10.0, 60.0), 3),
        "air_humidity": round(_clip(air_humidity, 30.0, 100.0), 3),
        "ventilation": round(_clip(ventilation, 0.0, 5.0), 3),
    }