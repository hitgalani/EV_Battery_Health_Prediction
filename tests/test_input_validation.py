import unittest
from unittest.mock import Mock

from Python_Code.input_validation import (
    read_battery_measurements,
    validate_battery_measurements,
)


class ValidateBatteryMeasurementsTests(unittest.TestCase):
    def test_accepts_valid_measurements_and_ratio_boundaries(self):
        self.assertEqual(
            validate_battery_measurements(["48", "400", "25", "0", "1.49"]),
            (48.0, 400.0, 25.0, 0.0, 1.49),
        )
        self.assertEqual(
            validate_battery_measurements([0, 0, -12.9, 1, 0]),
            (0.0, 0.0, -12.9, 1.0, 0.0),
        )

    def test_requires_exactly_five_numeric_values(self):
        with self.assertRaisesRegex(ValueError, "exactly five"):
            validate_battery_measurements([1, 2, 3])
        with self.assertRaisesRegex(ValueError, "must be a number"):
            validate_battery_measurements([1, 2, "unknown", 0.5, 1])

    def test_rejects_non_finite_measurements(self):
        for invalid in ("nan", "inf", "-inf"):
            with self.subTest(value=invalid):
                with self.assertRaisesRegex(ValueError, "finite"):
                    validate_battery_measurements([1, 2, 3, 0.5, invalid])

    def test_rejects_negative_nonnegative_measurements(self):
        for index in (0, 1, 4):
            values = [1, 2, 3, 0.5, 1]
            values[index] = -1
            with self.subTest(index=index):
                with self.assertRaisesRegex(ValueError, "cannot be negative"):
                    validate_battery_measurements(values)

    def test_rejects_fast_charge_ratios_outside_zero_to_one(self):
        for ratio in (-0.01, 1.01):
            with self.subTest(ratio=ratio):
                with self.assertRaisesRegex(ValueError, "between 0 and 1"):
                    validate_battery_measurements([1, 2, 3, ratio, 1])

    def test_reports_incomplete_interactive_input(self):
        input_function = Mock(side_effect=["48", EOFError])
        with self.assertRaisesRegex(ValueError, "Input ended"):
            read_battery_measurements(input_function)


if __name__ == "__main__":
    unittest.main()
