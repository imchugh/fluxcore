"""Tests for fluxcore/orchestration/dataframe_builder.py's assembly steps."""

import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd

from fluxcore.domain.enums import StatisticType, VariableType
from fluxcore.orchestration import dataframe_builder


def _registry(
    *raw_names,
    group="g",
    statistic=StatisticType.AVG,
    variable_type=VariableType.CONTINUOUS,
):
    return {
        f"{raw}#0": SimpleNamespace(
            raw_name=raw,
            alias=f"{raw}#0",
            file_group=group,
            raw_statistic_type=statistic,
            variable_type=variable_type,
        )
        for raw in raw_names
    }


def _file_group(files, expected, group="g"):
    return SimpleNamespace(
        group=group,
        variables_by_file={f: None for f in files},
        expected_variables=set(expected),
    )


def _frame(start, n, **cols):
    idx = pd.date_range(start, periods=n, freq="30min", name="time")
    return pd.DataFrame(
        {k: np.full(n, v, dtype=float) for k, v in cols.items()}, index=idx
    )


class BuildFileGroupDataframeTestCase(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(
            dataframe_builder, "_apply_conversions", side_effect=lambda df, **_: df
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def _build(self, frames_by_file, expected, start_date=None, specs=None):
        return dataframe_builder._build_file_group_dataframe(
            file_group=_file_group(frames_by_file, expected),
            loader=lambda f: frames_by_file[f],
            specs_by_alias=specs or _registry(*expected),
            start_date=start_date,
            time_step=30,
        )

    def test_configured_variable_missing_from_recent_file_is_nan_filled(self):
        # Tpanel only exists in the old backup file; an incremental read from
        # a start date after it ends must still carry the column (all NaN).
        frames = {
            "backup.dat": _frame("2026-01-01", 4, Ta=1.0, Tpanel=20.0),
            "master.dat": _frame("2026-10-14 10:00", 3, Ta=2.0),
        }
        out = self._build(
            frames, ["Ta", "Tpanel"], start_date=pd.Timestamp("2026-10-14 10:00")
        )

        self.assertEqual(sorted(out.columns), ["Ta#0", "Tpanel#0"])
        self.assertEqual(len(out), 3)
        self.assertTrue(out["Tpanel#0"].isna().all())

    def test_full_read_keeps_historical_values(self):
        frames = {
            "backup.dat": _frame("2026-01-01", 2, Ta=1.0, Tpanel=20.0),
            "master.dat": _frame("2026-01-01 01:00", 2, Ta=2.0),
        }
        out = self._build(frames, ["Ta", "Tpanel"])

        self.assertEqual(out["Tpanel#0"].notna().sum(), 2)

    def test_overlaps_cascade_in_file_order(self):
        # Files arrive in FileGroup.all_files order (master, newest backup,
        # older backup, patch). Each takes only the timestamps no earlier
        # file has, regardless of how the timestamps interleave.
        frames = {
            "master.dat": _frame("2026-01-01 02:00", 2, Ta=1.0),
            "f.dat.1.backup": _frame("2026-01-01 01:00", 3, Ta=2.0),
            "f.dat.backup": _frame("2026-01-01 00:00", 4, Ta=3.0),
            "f.dat.patch": _frame("2026-01-01 00:00", 6, Ta=4.0),
        }
        out = self._build(frames, ["Ta"])

        self.assertEqual(out["Ta#0"].tolist(), [3.0, 3.0, 2.0, 2.0, 1.0, 1.0])

    def test_full_overlap_keeps_master_throughout(self):
        # Large enough that an unstable sort would scramble which file's
        # duplicate comes first (small arrays happen to sort stably).
        frames = {
            "master.dat": _frame("2026-01-01", 500, Ta=1.0),
            "f.dat.backup": _frame("2026-01-01", 500, Ta=2.0),
        }
        out = self._build(frames, ["Ta"])

        self.assertTrue((out["Ta#0"] == 1.0).all())

    def test_patch_fills_only_gaps(self):
        master = _frame("2026-01-01", 6, Ta=1.0).drop(
            pd.to_datetime(["2026-01-01 01:00", "2026-01-01 01:30"])
        )
        frames = {
            "master.dat": master,
            "f.dat.patch": _frame("2026-01-01", 6, Ta=9.0),
        }
        out = self._build(frames, ["Ta"])

        self.assertEqual(out["Ta#0"].tolist(), [1.0, 1.0, 9.0, 9.0, 1.0, 1.0])

    def test_group_with_no_rows_since_start_keeps_columns(self):
        frames = {"master.dat": _frame("2026-01-01", 2, Ta=1.0)}
        out = self._build(frames, ["Ta"], start_date=pd.Timestamp("2026-10-14"))

        self.assertEqual(list(out.columns), ["Ta#0"])
        self.assertEqual(len(out), 0)


class ImplausibleTimestampTestCase(BuildFileGroupDataframeTestCase):
    """Records from a wrong logger clock are dropped as each file is read."""

    def _build_window(self, frames_by_file, expected, valid_from, valid_to):
        return dataframe_builder._build_file_group_dataframe(
            file_group=_file_group(frames_by_file, expected),
            loader=lambda f: frames_by_file[f],
            specs_by_alias=_registry(*expected),
            time_step=30,
            valid_from=valid_from,
            valid_to=valid_to,
        )

    def test_clock_reset_records_are_dropped(self):
        # A logger whose clock reset to 1988 mid-file, then was set right.
        bogus = _frame("1988-02-16 15:30", 3, Ta=9.0)
        good = _frame("2026-11-04 08:30", 3, Ta=1.0)
        frames = {"master.dat": pd.concat([good, bogus])}
        valid_from, valid_to = dataframe_builder.plausible_record_window(
            "2012-12-01", now=pd.Timestamp("2026-12-08 12:00")
        )
        with self.assertLogs(dataframe_builder.logger, "WARNING") as logs:
            out = self._build_window(frames, ["Ta"], valid_from, valid_to)

        self.assertEqual(out.index.min(), pd.Timestamp("2026-11-04 08:30"))
        self.assertEqual(len(out), 3)
        self.assertIn("Dropped 3 record(s)", logs.output[0])

    def test_future_records_are_dropped(self):
        frames = {"master.dat": _frame("2026-12-08 11:00", 4, Ta=1.0)}
        valid_from, valid_to = dataframe_builder.plausible_record_window(
            None, now=pd.Timestamp("2026-12-07 11:30")
        )
        with self.assertLogs(dataframe_builder.logger, "WARNING"):
            out = self._build_window(frames, ["Ta"], valid_from, valid_to)
        self.assertEqual(out.index.max(), pd.Timestamp("2026-12-08 11:30"))

    def test_install_period_before_commissioning_is_kept(self):
        # Test records a few weeks before the recorded commissioning date.
        frames = {"master.dat": _frame("2024-08-25 11:00", 4, Ta=1.0)}
        valid_from, valid_to = dataframe_builder.plausible_record_window(
            "2024-09-11", now=pd.Timestamp("2026-12-08")
        )
        out = self._build_window(frames, ["Ta"], valid_from, valid_to)
        self.assertEqual(len(out), 4)

    def test_no_window_keeps_everything(self):
        frames = {"master.dat": _frame("1988-02-16 15:30", 3, Ta=1.0)}
        out = self._build_window(frames, ["Ta"], None, None)
        self.assertEqual(len(out), 3)


class FasterTableAggregationTestCase(BuildFileGroupDataframeTestCase):
    def _ten_minute(self, start, n, value=1.0):
        idx = pd.date_range(start, periods=n, freq="10min", name="time")
        return pd.DataFrame({"P": np.full(n, value)}, index=idx)

    def test_sum_table_is_summed_onto_the_time_step(self):
        frames = {"master.dat": self._ten_minute("2026-10-14 10:10", 6)}
        specs = _registry("P", statistic=StatisticType.SUM)
        out = self._build(frames, ["P"], specs=specs)

        self.assertEqual(out["P#0"].tolist(), [3.0, 3.0])
        self.assertEqual(out.index[0], pd.Timestamp("2026-10-14 10:30"))

    def test_incremental_tail_keeps_the_first_period_whole(self):
        # The loader starts a period early (start_date - time_step), so the
        # 11:00 period has its 10:40 and 10:50 records; it's trimmed after.
        frames = {"master.dat": self._ten_minute("2026-10-14 10:30", 4)}
        specs = _registry("P", statistic=StatisticType.SUM)
        out = self._build(
            frames, ["P"], start_date=pd.Timestamp("2026-10-14 11:00"), specs=specs
        )

        self.assertEqual(list(out.index), [pd.Timestamp("2026-10-14 11:00")])
        self.assertEqual(out["P#0"].tolist(), [3.0])

    def test_incomplete_period_falls_to_the_next_file(self):
        # master starts mid-period; the backup's complete period fills it.
        frames = {
            "master.dat": self._ten_minute("2026-10-14 10:20", 5, value=1.0),
            "f.dat.backup": self._ten_minute("2026-10-14 10:10", 3, value=2.0),
        }
        specs = _registry("P", statistic=StatisticType.SUM)
        out = self._build(frames, ["P"], specs=specs)

        self.assertEqual(out["P#0"].tolist(), [6.0, 3.0])

    def test_quality_flag_takes_its_worst_record(self):
        frame = self._ten_minute("2026-10-14 10:10", 6, value=0.0)
        frame.iloc[1, 0] = -1.0
        specs = _registry("P", statistic=None, variable_type=VariableType.QUALITY_FLAG)
        out = self._build({"master.dat": frame}, ["P"], specs=specs)

        self.assertEqual(out["P#0"].tolist(), [-1.0, 0.0])

    def test_unaggregatable_statistic_raises(self):
        frames = {"master.dat": self._ten_minute("2026-10-14 10:10", 3)}
        specs = _registry("P", statistic=StatisticType.STDEV)
        with self.assertRaisesRegex(ValueError, "can't be combined"):
            self._build(frames, ["P"], specs=specs)


class FluxExtentTruncationTestCase(unittest.TestCase):
    """Step 5: output is truncated to the flux record's extent."""

    def _build(self, frames_by_group, start_date=None, specs_by_alias=None):
        groups = {name: SimpleNamespace(file_format="TOA5") for name in frames_by_group}
        patches = [
            mock.patch.object(dataframe_builder.raw_data_loader, "get_data_loader"),
            mock.patch.object(
                dataframe_builder,
                "_build_file_group_dataframe",
                side_effect=lambda file_group, **_: frames_by_group[
                    next(k for k, v in groups.items() if v is file_group)
                ],
            ),
            mock.patch.object(
                dataframe_builder,
                "_merge_overlapping_variables",
                side_effect=lambda df, **_: df,
            ),
            mock.patch.object(
                dataframe_builder,
                "_rename_to_canonical",
                side_effect=lambda df, **_: df,
            ),
        ]
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)
        return dataframe_builder.build_dataframe(
            file_groups=groups,
            specs_by_alias=specs_by_alias or {},
            start_date=start_date,
            flux_file="flux",
            time_step=30,
        )

    def test_full_build_trims_ancillary_to_the_flux_extent(self):
        out = self._build(
            {
                "flux": _frame("2026-01-02 00:00", 4, Fc=1.0),
                "met": _frame("2026-01-01 22:00", 12, Ta=2.0),
            }
        )
        self.assertEqual(out.index.min(), pd.Timestamp("2026-01-02 00:00"))
        self.assertEqual(out.index.max(), pd.Timestamp("2026-01-02 01:30"))

    # A logger changeover: Fc's old era is in "old_flux", its new era in
    # "flux" (the current flux file); "soil" feeds only its own variable.
    CHANGEOVER_SPECS = {
        "Fc#0": SimpleNamespace(
            canonical_name="Fc", file_group="old_flux", calculate_from=None
        ),
        "Fc#1": SimpleNamespace(
            canonical_name="Fc", file_group="flux", calculate_from=None
        ),
        "Ts#0": SimpleNamespace(
            canonical_name="Ts", file_group="soil", calculate_from=None
        ),
    }

    def test_full_build_spans_a_stitched_earlier_flux_file(self):
        out = self._build(
            {
                "old_flux": _frame("2026-01-01 00:00", 4, Fc_old=1.0),
                "flux": _frame("2026-01-03 00:00", 4, Fc=1.0),
            },
            specs_by_alias=self.CHANGEOVER_SPECS,
        )
        self.assertEqual(out.index.min(), pd.Timestamp("2026-01-01 00:00"))
        self.assertEqual(out.index.max(), pd.Timestamp("2026-01-03 01:30"))

    def test_full_build_fills_a_changeover_gap_on_the_time_grid(self):
        """No file group has records between the old era's last record and
        the new era's first: the gap is missing-value rows, not a jump."""
        out = self._build(
            {
                "old_flux": _frame("2026-01-01 00:00", 4, Fc_old=1.0),
                "flux": _frame("2026-01-03 00:00", 4, Fc=1.0),
            },
            specs_by_alias=self.CHANGEOVER_SPECS,
        )
        steps = out.index.to_series().diff().dropna()
        self.assertTrue((steps == pd.Timedelta("30min")).all())
        self.assertEqual(len(out), 2 * 48 + 4)
        self.assertTrue(
            out.loc["2026-01-01 02:00":"2026-01-02 23:30"].isna().all().all()
        )

    def test_ancillary_predating_both_flux_eras_is_still_trimmed(self):
        out = self._build(
            {
                "soil": _frame("2025-12-30 00:00", 4, Ts=3.0),
                "old_flux": _frame("2026-01-01 00:00", 4, Fc_old=1.0),
                "flux": _frame("2026-01-03 00:00", 4, Fc=1.0),
            },
            specs_by_alias=self.CHANGEOVER_SPECS,
        )
        self.assertEqual(out.index.min(), pd.Timestamp("2026-01-01 00:00"))

    def test_tail_ends_at_the_current_flux_file_not_an_earlier_era(self):
        out = self._build(
            {
                "old_flux": _frame("2026-01-02 00:00", 6, Fc_old=1.0),
                "flux": _frame("2026-01-02 00:00", 2, Fc=1.0),
            },
            start_date=pd.Timestamp("2026-01-02 00:00"),
            specs_by_alias=self.CHANGEOVER_SPECS,
        )
        self.assertEqual(out.index.max(), pd.Timestamp("2026-01-02 00:30"))

    def test_tail_keeps_rows_before_the_first_new_flux_record(self):
        # A flux gap right after the checkpoint: the tail must still start
        # at start_date, as a full build would, not at the first flux record.
        start = pd.Timestamp("2026-01-02 00:00")
        met = _frame("2026-01-02 00:00", 6, Ta=2.0)
        flux = _frame("2026-01-02 01:30", 2, Fc=1.0).reindex(met.index)
        out = self._build({"flux": flux.dropna(), "met": met}, start_date=start)
        self.assertEqual(out.index.min(), start)
        self.assertEqual(out.index.max(), pd.Timestamp("2026-01-02 02:00"))

    def test_tail_starts_at_start_date_even_with_no_earlier_rows(self):
        # Only the flux group has rows, and they start after a gap: the tail
        # is still padded back to start_date, as a full build's grid would be.
        start = pd.Timestamp("2026-01-02 00:00")
        out = self._build(
            {
                "flux": _frame("2026-01-02 01:30", 2, Fc=1.0),
                "met": _frame("2026-01-02 00:00", 0, Ta=2.0),
            },
            start_date=start,
        )
        self.assertEqual(out.index.min(), start)
        self.assertEqual(len(out), 5)
        self.assertEqual(out["Fc"].notna().sum(), 2)

    def test_tail_ends_at_the_last_flux_record(self):
        out = self._build(
            {
                "flux": _frame("2026-01-02 00:00", 2, Fc=1.0),
                "met": _frame("2026-01-02 00:00", 6, Ta=2.0),
            },
            start_date=pd.Timestamp("2026-01-02 00:00"),
        )
        self.assertEqual(out.index.max(), pd.Timestamp("2026-01-02 00:30"))

    def test_tail_without_new_flux_records_is_empty(self):
        no_flux = _frame("2026-01-02 00:00", 0, Fc=1.0)
        out = self._build(
            {"flux": no_flux, "met": _frame("2026-01-02 00:00", 6, Ta=2.0)},
            start_date=pd.Timestamp("2026-01-02 00:00"),
        )
        self.assertEqual(len(out), 0)


if __name__ == "__main__":
    unittest.main()


def _spec(alias, quantity, site_units, canonical_units, begin=None, end=None):
    return SimpleNamespace(
        alias=alias,
        canonical_name=alias.split("#")[0],
        quantity=quantity,
        site_units=site_units,
        canonical_units=canonical_units,
        statistic_type=StatisticType.AVG,
        raw_statistic_type=StatisticType.AVG,
        variable_type=VariableType.CONTINUOUS,
        begin=begin,
        end=end,
        calculate_from=None,
    )


class AuxiliaryConversionTestCase(unittest.TestCase):
    """A mixing-ratio covariance is rebased with the site's dry-air density."""

    def setUp(self):
        idx = pd.date_range("2024-01-01 00:30", periods=4, freq="30min", name="time")
        self.df = pd.DataFrame(
            {
                "UzC#0": [0.5, 0.5, np.nan, np.nan],  # already mg/m^2/s
                "UzC#1": [np.nan, np.nan, 2.0, 2.0],  # m.umol/mol/s
                "Rhod#0": [1.0, 1.0, 0.9, 0.8],
            },
            index=idx,
        )
        self.specs = {
            "UzC#0": _spec(
                "UzC#0", "UzC", "mg/m^2/s", "mg/m^2/s", end="2024-01-01 01:00"
            ),
            "UzC#1": _spec(
                "UzC#1", "UzC", "m.umol/mol/s", "mg/m^2/s", begin="2024-01-01 01:30"
            ),
            "Rhod#0": _spec("Rhod#0", "Rhod", "kg/m^3", "kg/m^3"),
        }

    def test_only_the_mixing_ratio_era_is_rebased(self):
        out = dataframe_builder._apply_conversions(self.df.copy(), self.specs)
        self.assertEqual(out["UzC#1"].iloc[2], 2.0)  # left for the next step
        out = dataframe_builder._apply_auxiliary_conversions(out, self.specs)
        np.testing.assert_allclose(out["UzC#0"].iloc[:2], [0.5, 0.5])
        moles = np.array([0.9, 0.8]) * 1000 / 28.97
        np.testing.assert_allclose(out["UzC#1"].iloc[2:], moles * 2.0 * 44.01 / 1000)

    def test_missing_density_variable_raises(self):
        specs = {k: v for k, v in self.specs.items() if k != "Rhod#0"}
        with self.assertRaisesRegex(ValueError, "needs one Rhod variable"):
            dataframe_builder._apply_auxiliary_conversions(self.df.copy(), specs)
