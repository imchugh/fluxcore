"""Tests for fluxcore/infrastructure/data_conditioning.py."""

import unittest

import numpy as np
import pandas as pd

from fluxcore.infrastructure.data_conditioning import (
    aggregate_to_interval,
    condition_dataframe,
    infer_interval,
)


def _frame(times):
    idx = pd.DatetimeIndex(pd.to_datetime(times, format="ISO8601"), name="time")
    return pd.DataFrame({"x": np.arange(len(idx), dtype=float)}, index=idx)


class ConditionDataframeTestCase(unittest.TestCase):
    def test_single_record_with_interval_out(self):
        # An incremental tail with one new record: must not try to infer.
        out = condition_dataframe(_frame(["2026-10-14 05:30"]), interval_out=30)

        self.assertEqual(len(out), 1)
        self.assertEqual(out.index[0], pd.Timestamp("2026-10-14 05:30"))

    def test_pads_missing_steps(self):
        out = condition_dataframe(
            _frame(["2026-10-14 00:00", "2026-10-14 01:30"]), interval_out=30
        )

        self.assertEqual(len(out), 4)
        self.assertTrue(out["x"].iloc[1:3].isna().all())

    def test_infers_interval_when_none_given(self):
        # Gaps of 10, 10 and 30 min: the median (10) wins over the gap.
        out = condition_dataframe(
            _frame(
                [
                    "2026-10-14 00:00",
                    "2026-10-14 00:10",
                    "2026-10-14 00:20",
                    "2026-10-14 00:50",
                ]
            )
        )

        self.assertEqual(out.index.freq, pd.Timedelta(minutes=10))
        self.assertEqual(len(out), 6)

    def test_off_grid_records_do_not_set_the_time_axis(self):
        # A corrupt line far off the grid (as loggers write when their clock
        # or memory fails) must not stretch the axis back to its date; its
        # values were never kept anyway.
        out = condition_dataframe(
            _frame(
                [
                    "1966-10-20 01:13:39.010828448",
                    "2026-10-14 00:00",
                    "2026-10-14 00:30",
                ]
            ),
            interval_out=30,
        )

        self.assertEqual(
            out.index.tolist(),
            _frame(["2026-10-14 00:00", "2026-10-14 00:30"]).index.tolist(),
        )
        self.assertEqual(out["x"].tolist(), [1.0, 2.0])

    def test_off_grid_edge_record_drops_and_values_are_unchanged(self):
        # After a program restart the first record can be off the half-hour;
        # it used to give an empty leading row, never a value.
        times = ["2026-10-14 12:17:03", "2026-10-14 12:30", "2026-10-14 13:00"]
        with self.assertLogs(
            "fluxcore.infrastructure.data_conditioning", level="INFO"
        ) as logs:
            out = condition_dataframe(_frame(times), interval_out=30)

        self.assertEqual(out.index[0], pd.Timestamp("2026-10-14 12:30"))
        self.assertEqual(out["x"].tolist(), [1.0, 2.0])
        self.assertIn("1 off-grid", logs.output[0])

    def test_single_record_without_any_interval_raises_clearly(self):
        with self.assertRaisesRegex(ValueError, "fewer than two"):
            condition_dataframe(_frame(["2026-10-14 05:30"]))


class InferIntervalTestCase(unittest.TestCase):
    def test_median_ignores_occasional_gap(self):
        df = _frame(
            [
                "2026-10-14 00:00",
                "2026-10-14 00:30",
                "2026-10-14 01:00",
                "2026-10-14 03:00",
            ]
        )
        self.assertEqual(infer_interval(df), 30)


if __name__ == "__main__":
    unittest.main()


def _ten_minute(start, n, **cols):
    idx = pd.date_range(start, periods=n, freq="10min", name="time")
    return pd.DataFrame({k: list(v) for k, v in cols.items()}, index=idx)


class AggregateToIntervalTestCase(unittest.TestCase):
    def test_periods_end_at_their_timestamp(self):
        # 10:10-10:30 make the 10:30 period, 10:40-11:00 the 11:00 one.
        df = _ten_minute(
            "2026-10-14 10:10", 6, T=[1, 2, 3, 4, 5, 6], P=[0, 1, 2, 0, 0, 4]
        )
        out = aggregate_to_interval(df, 30, {"T": "mean", "P": "sum"})

        self.assertEqual(
            list(out.index),
            list(pd.to_datetime(["2026-10-14 10:30", "2026-10-14 11:00"])),
        )
        self.assertEqual(out["T"].tolist(), [2.0, 5.0])
        self.assertEqual(out["P"].tolist(), [3.0, 4.0])

    def test_extreme_keeps_the_sign_of_the_record_furthest_from_zero(self):
        df = _ten_minute("2026-10-14 10:10", 6, F=[0, -1, 0, 1, 9, 0])
        out = aggregate_to_interval(df, 30, {"F": "extreme"})

        self.assertEqual(out["F"].tolist(), [-1.0, 9.0])

    def test_min_max_and_end(self):
        df = _ten_minute("2026-10-14 10:10", 3, A=[5, 1, 3], B=[5, 1, 3], C=[5, 1, 3])
        out = aggregate_to_interval(df, 30, {"A": "min", "B": "max", "C": "end"})

        self.assertEqual(out.iloc[0].tolist(), [1.0, 5.0, 3.0])

    def test_partial_periods_are_dropped(self):
        # Starts at 10:20 (10:30 period short of 10:10) and is missing 10:50.
        df = _ten_minute("2026-10-14 10:20", 8, P=[1] * 8).drop(
            pd.Timestamp("2026-10-14 10:50")
        )
        out = aggregate_to_interval(df, 30, {"P": "sum"})

        self.assertEqual(list(out.index), [pd.Timestamp("2026-10-14 11:30")])
        self.assertEqual(out["P"].tolist(), [3.0])

    def test_a_missing_value_blanks_only_its_column(self):
        df = _ten_minute("2026-10-14 10:10", 3, T=[1, float("nan"), 3], P=[1, 1, 1])
        out = aggregate_to_interval(df, 30, {"T": "mean", "P": "sum"})

        self.assertTrue(pd.isna(out["T"].iloc[0]))
        self.assertEqual(out["P"].tolist(), [3.0])

    def test_off_grid_record_cannot_stand_in_for_a_missing_one(self):
        df = _ten_minute("2026-10-14 10:10", 3, P=[1, 1, 1]).drop(
            pd.Timestamp("2026-10-14 10:20")
        )
        df.loc[pd.Timestamp("2026-10-14 10:23")] = 5
        out = aggregate_to_interval(df, 30, {"P": "sum"}, native_interval=10)

        self.assertEqual(len(out), 0)

    def test_table_not_faster_is_unchanged(self):
        df = _frame(["2026-10-14 10:00", "2026-10-14 10:30"])
        out = aggregate_to_interval(df, 30, {"x": "mean"})

        pd.testing.assert_frame_equal(out, df)

    def test_bad_requests_raise(self):
        df = _ten_minute("2026-10-14 10:10", 3, P=[1, 1, 1])
        with self.assertRaisesRegex(ValueError, "No aggregation method"):
            aggregate_to_interval(df, 30, {})
        with self.assertRaisesRegex(ValueError, "Unknown aggregation"):
            aggregate_to_interval(df, 30, {"P": "median"})
        with self.assertRaisesRegex(ValueError, "whole multiple"):
            aggregate_to_interval(df, 25, {"P": "sum"})
