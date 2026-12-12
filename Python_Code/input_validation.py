"""Validation helpers for interactive battery predictions."""

import math
from collections.abc import Callable, Iterable


_MEASUREMENT_NAMES = (
    "Vehicle age",
    "Total charging cycles",
    "Average temperature",
    "Fast-charge ratio",
    "Average discharge rate",
)
_PROMPTS = (
    "Vehicle age (months): ",
    "Total charging cycles: ",
    "Average temperature (C): ",
    "Fast-charge ratio (0 to 1): ",
    "Average discharge rate (C-rate): ",
)


def validate_battery_measurements(values: Iterable[object]) -> tuple[float, ...]:
    """Return five finite measurements after checking their valid ranges."""
    try:
        raw_values = tuple(values)
    except TypeError as error:
        raise ValueError("Enter exactly five battery measurements.") from error

    if len(raw_values) != len(_MEASUREMENT_NAMES):
        raise ValueError("Enter exactly five battery measurements.")

    measurements = []
    for name, raw_value in zip(_MEASUREMENT_NAMES, raw_values):
        try:
            value = float(raw_value)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"{name} must be a number.") from error
        if not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number.")
        measurements.append(value)

    for index in (0, 1, 4):
        if measurements[index] < 0:
            raise ValueError(f"{_MEASUREMENT_NAMES[index]} cannot be negative.")
    if not 0 <= measurements[3] <= 1:
        raise ValueError("Fast-charge ratio must be between 0 and 1.")

    return tuple(measurements)


def read_battery_measurements(
    input_function: Callable[[str], str] | None = None,
) -> tuple[float, ...]:
    """Prompt for and validate the five measurements used by the models."""
    read_value = input if input_function is None else input_function
    try:
        values = [read_value(prompt) for prompt in _PROMPTS]
    except EOFError as error:
        raise ValueError("Input ended before all five measurements were entered.") from error
    return validate_battery_measurements(values)
