"""Tests for orchestration/L2_pipeline.py."""

import unittest

import numpy as np
import pandas as pd
import xarray as xr

from fluxcore.domain.flags import FLAG_CODES
from fluxcore.orchestration import L2_pipeline
from fluxcore.services.metadata import L2_config_schema
from fluxcore.services.metadata.L2_config_schema import (
    ExcludeDatesSpec,
    RangeCheckSpec,
    SiteQCConfig,
    VariableQCSpec,
)


def _build_dataset(n=10, time_step=30):
    idx = pd.date_range("2020-01-01", periods=n, freq=f"{time_step}min")
    lat, lon = [0.0], [0.0]

    def _var(values):
        return (
            ("time", "latitude", "longitude"),
            np.array(values, dtype=float).reshape(n, 1, 1),
        )

    ta = [10.0] * n
    ta[3] = 200.0  # out of range
    fco2 = [1.0] * n

    ds = xr.Dataset(
        {
            "Ta_Av": _var(ta),
            "Ta_Av_QCFlag": (
                ("time", "latitude", "longitude"),
                np.zeros((n, 1, 1), dtype=int),
            ),
            "Fco2": _var(fco2),
            "crs": 0,
        },
        coords={"time": idx, "latitude": lat, "longitude": lon},
    )
    ds.attrs["time_step"] = time_step
    return ds


class ApplyQCTestCase(unittest.TestCase):
    def test_range_check_masks_and_flags(self):
        ds = _build_dataset()
        qc_config = SiteQCConfig(
            site_name="TestSite",
            variables={
                "Ta_Av": VariableQCSpec(
                    range_check=RangeCheckSpec(lower=-10, upper=50)
                ),
            },
        )
        out = L2_pipeline.apply_qc(ds, qc_config)

        ta_values = out["Ta_Av"].squeeze(("latitude", "longitude")).values
        self.assertTrue(np.isnan(ta_values[3]))
        self.assertFalse(np.isnan(ta_values[0]))

        flags = out["Ta_Av_QCFlag"].squeeze(("latitude", "longitude")).values
        self.assertEqual(flags[3], FLAG_CODES["range_check"])
        self.assertEqual(flags[0], 0)

    def test_checks_run_recorded_in_attrs(self):
        ds = _build_dataset()
        qc_config = SiteQCConfig(
            site_name="TestSite",
            variables={
                "Ta_Av": VariableQCSpec(
                    range_check=RangeCheckSpec(lower=-10, upper=50),
                    exclude_dates=[
                        ExcludeDatesSpec(start="2024-01-01 01:00", comment="why")
                    ],
                ),
                "Fco2": VariableQCSpec(dependency_check=["Ta_Av"]),
            },
        )
        out = L2_pipeline.apply_qc(ds, qc_config)
        ta = out["Ta_Av"].attrs
        self.assertEqual(ta["range_check"], "-10.0,50.0")
        self.assertEqual(ta["exclude_dates"], "2024-01-01 01:00,")
        self.assertNotIn("dependency_check", ta)
        self.assertEqual(out["Fco2"].attrs["dependency_check"], "Ta_Av")
        for key in ("range_check", "exclude_dates", "dependency_check"):
            self.assertIn(key, L2_pipeline.QC_ATTRS)

    def test_unconfigured_variable_passes_through(self):
        ds = _build_dataset()
        qc_config = SiteQCConfig(
            site_name="TestSite",
            variables={
                "Ta_Av": VariableQCSpec(
                    range_check=RangeCheckSpec(lower=-10, upper=50)
                ),
            },
        )
        out = L2_pipeline.apply_qc(ds, qc_config)
        xr.testing.assert_identical(out["Fco2"], ds["Fco2"])

    def test_chained_dependency_propagates(self):
        ds = _build_dataset()
        qc_config = SiteQCConfig(
            site_name="TestSite",
            variables={
                "Ta_Av": VariableQCSpec(
                    range_check=RangeCheckSpec(lower=-10, upper=50)
                ),
                "Fco2": VariableQCSpec(dependency_check=["Ta_Av"]),
            },
        )
        out = L2_pipeline.apply_qc(ds, qc_config)

        fco2_values = out["Fco2"].squeeze(("latitude", "longitude")).values
        self.assertTrue(np.isnan(fco2_values[3]))

        flags = out["Fco2_QCFlag"].squeeze(("latitude", "longitude")).values
        self.assertEqual(flags[3], FLAG_CODES["dependency_check"])

    def test_missing_bit_set_for_nan_input(self):
        ds = _build_dataset()
        ds["Ta_Av"][5, 0, 0] = np.nan
        qc_config = SiteQCConfig(
            site_name="TestSite",
            variables={"Ta_Av": VariableQCSpec()},
        )
        out = L2_pipeline.apply_qc(ds, qc_config)
        flags = out["Ta_Av_QCFlag"].squeeze(("latitude", "longitude")).values
        self.assertEqual(flags[5], FLAG_CODES["missing"])

    def test_later_check_wins_when_multiple_fail(self):
        ds = _build_dataset()  # Ta_Av[3] = 200.0, out of range
        qc_config = SiteQCConfig(
            site_name="TestSite",
            variables={
                "Ta_Av": VariableQCSpec(
                    range_check=RangeCheckSpec(lower=-10, upper=50),
                    exclude_dates=[
                        {"start": "2020-01-01T01:30:00", "end": "2020-01-01T01:30:00"},
                    ],
                ),
            },
        )
        out = L2_pipeline.apply_qc(ds, qc_config)
        flags = out["Ta_Av_QCFlag"].squeeze(("latitude", "longitude")).values
        # Index 3 fails both range_check and exclude_dates. PyFluxPro's own
        # execution order runs exclude_dates after range_check and
        # unconditionally overwrites -- so its code wins, not a sum of both.
        self.assertEqual(flags[3], FLAG_CODES["exclude_dates"])

    def test_dependency_check_can_overwrite_missing(self):
        ds = _build_dataset()
        ds["Fco2"][3, 0, 0] = np.nan  # Fco2 itself missing at index 3
        qc_config = SiteQCConfig(
            site_name="TestSite",
            variables={
                "Ta_Av": VariableQCSpec(
                    range_check=RangeCheckSpec(lower=-10, upper=50)
                ),
                "Fco2": VariableQCSpec(dependency_check=["Ta_Av"]),
            },
        )
        out = L2_pipeline.apply_qc(ds, qc_config)
        flags = out["Fco2_QCFlag"].squeeze(("latitude", "longitude")).values
        # Fco2[3] is itself NaN (would be "missing"=1) AND its precursor
        # Ta_Av[3] fails range_check -- dependency_check only tests the
        # precursor's flag, not Fco2's own value, and (matching PyFluxPro's
        # general unconditional-overwrite pattern) overwrites regardless.
        self.assertEqual(flags[3], FLAG_CODES["dependency_check"])


class FlagCheckTestCase(unittest.TestCase):
    def _ds(self):
        n = 10
        idx = pd.date_range("2020-01-01", periods=n, freq="30min")
        dims = ("time", "latitude", "longitude")
        flag = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, np.nan]).reshape(n, 1, 1)
        ds = xr.Dataset(
            {
                "Fco2": (dims, np.ones((n, 1, 1))),
                "Fco2_QC": (dims, flag),
                "Fco2_QC_QCFlag": (dims, np.zeros((n, 1, 1), dtype=int)),
                "crs": 0,
            },
            coords={"time": idx, "latitude": [0.0], "longitude": [0.0]},
        )
        ds.attrs["time_step"] = 30
        return ds

    def _config(self, **extra):
        spec = VariableQCSpec(
            flag_check=L2_config_schema.FlagCheckSpec(
                source=["Fco2_QC"], reject=[8, 9]
            ),
            **extra,
        )
        return SiteQCConfig(site_name="TestSite", variables={"Fco2": spec})

    def test_rejected_flags_mask_target_with_code_9(self):
        out = L2_pipeline.apply_qc(self._ds(), self._config())
        flags = out["Fco2_QCFlag"].squeeze(("latitude", "longitude")).values
        self.assertEqual(flags.tolist(), [0] * 7 + [9, 9, 0])
        fco2 = out["Fco2"].squeeze(("latitude", "longitude")).values
        self.assertTrue(np.isnan(fco2[7]) and np.isnan(fco2[8]))
        self.assertFalse(np.isnan(fco2[0]))

    def test_flag_variable_left_unmasked_and_its_qcflag_dropped(self):
        ds = self._ds()
        out = L2_pipeline.apply_qc(ds, self._config())
        xr.testing.assert_identical(out["Fco2_QC"], ds["Fco2_QC"])
        self.assertNotIn("Fco2_QC_QCFlag", out)

    def test_later_exclude_dates_overrides_flag_check(self):
        cfg = self._config(
            exclude_dates=[
                {"start": "2020-01-01T03:30:00", "end": "2020-01-01T03:30:00"}
            ]
        )
        out = L2_pipeline.apply_qc(self._ds(), cfg)
        flags = out["Fco2_QCFlag"].squeeze(("latitude", "longitude")).values
        # Record 7 (03:30) is flagged by both; PyFluxPro order lets the later
        # exclude_dates check win.
        self.assertEqual(flags[7], FLAG_CODES["exclude_dates"])
        self.assertEqual(flags[8], FLAG_CODES["flag_check"])


class ApplyQCWithResolvedDefaultsIntegrationTestCase(unittest.TestCase):
    """apply_qc no longer knows about defaults at all -- range_defaults and
    _dependency_defaults.yml resolution now happen upstream, in
    L2_config_schema.resolve_qc_config, before apply_qc ever runs (see
    tests/test_L2_config_schema.py for resolve_qc_config's own tests).
    This is the one integration behavior worth covering here: a merged-in
    default range_check on a dependency_check *source* has to correctly
    propagate through dependency_graph_order()/resolved_bad to whatever
    depends on it, exactly as if it had been explicitly configured -- easy
    to get subtly wrong even though no per-check logic in apply_qc itself
    changed.
    """

    def test_default_range_check_on_dependency_source_propagates(self):
        idx = pd.date_range("2020-01-01", periods=5, freq="30min")
        diag = np.array([0.0, 0.0, 0.0, 5000.0, 0.0]).reshape(5, 1, 1)
        fco2 = np.array([1.0, 1.0, 1.0, 1.0, 1.0]).reshape(5, 1, 1)
        ds = xr.Dataset(
            {
                "Diag_SONIC": (("time", "latitude", "longitude"), diag),
                "Fco2": (("time", "latitude", "longitude"), fco2),
                "crs": 0,
            },
            coords={"time": idx, "latitude": [0.0], "longitude": [0.0]},
        )
        ds.attrs["time_step"] = 30

        site_config = SiteQCConfig(site_name="TestSite", variables={})
        dependency_defaults = {
            "Fco2": VariableQCSpec(dependency_check=["Diag_SONIC"]),
        }
        range_defaults = {"Diag": {"SONIC": [0, 1000]}}

        merged = L2_config_schema.resolve_qc_config(
            site_config, dependency_defaults, range_defaults, ds
        )
        out = L2_pipeline.apply_qc(ds, merged)

        fco2_flags = out["Fco2_QCFlag"].squeeze(("latitude", "longitude")).values
        self.assertEqual(fco2_flags[3], FLAG_CODES["dependency_check"])
        self.assertEqual(fco2_flags[0], 0)


class CorrectionTestCase(unittest.TestCase):
    def _run(self, **spec):
        ds = _build_dataset()
        ds["Ta_Av"][5, 0, 0] = np.nan
        qc_config = SiteQCConfig(
            site_name="TestSite",
            variables={"Ta_Av": VariableQCSpec.model_validate(spec)},
        )
        out = L2_pipeline.apply_qc(ds, qc_config)
        return (
            out["Ta_Av"].squeeze().to_numpy(),
            out["Ta_Av_QCFlag"].squeeze().to_numpy(),
            out["Ta_Av"].attrs,
        )

    def test_corrected_values_kept_and_flagged_10(self):
        # Window covers records 2-5: 3 is out of range after correction,
        # 5 is missing.
        values, flags, attrs = self._run(
            linear=[
                {"start": "2020-01-01 01:00", "end": "2020-01-01 02:30", "slope": 2.0}
            ],
            range_check={"lower": -10, "upper": 50},
        )
        self.assertEqual(values[2], 20.0)
        self.assertEqual(flags.tolist()[:7], [0, 0, 10, 2, 10, 1, 0])
        self.assertTrue(np.isnan(values[3]))
        self.assertEqual(
            attrs["linear_correction"], "2020-01-01 01:00,2020-01-01 02:30,2.0,0.0"
        )

    def test_absolute_runs_before_linear_and_is_flagged_10(self):
        ds = _build_dataset()
        ds["Ta_Av"][:] = -np.arange(10, dtype=float).reshape(10, 1, 1)
        qc_config = SiteQCConfig(
            site_name="TestSite",
            variables={
                "Ta_Av": VariableQCSpec.model_validate(
                    {
                        "absolute": [
                            {"start": "2020-01-01 02:00", "comment": "signed from here"}
                        ],
                        "linear": [{"start": "2020-01-01 04:00", "slope": 2.0}],
                    }
                )
            },
        )
        out = L2_pipeline.apply_qc(ds, qc_config)
        values = out["Ta_Av"].squeeze().to_numpy()
        flags = out["Ta_Av_QCFlag"].squeeze().to_numpy()
        # Records 0-3 untouched; 4-7 absolute; 8-9 absolute then doubled.
        np.testing.assert_array_equal(values, [0, -1, -2, -3, 4, 5, 6, 7, 16, 18])
        self.assertEqual(flags.tolist(), [0, 0, 0, 0] + [10] * 6)
        attrs = out["Ta_Av"].attrs
        self.assertEqual(attrs["absolute_correction"], "2020-01-01 02:00,")
        # Comments are config metadata only, never written to the output.
        self.assertNotIn("signed from here", str(attrs))

    def test_corrected_variable_is_good_for_dependents(self):
        ds = _build_dataset()
        qc_config = SiteQCConfig(
            site_name="TestSite",
            variables={
                "Ta_Av": VariableQCSpec.model_validate({"linear": [{"slope": 1.0}]}),
                "Fco2": VariableQCSpec(dependency_check=["Ta_Av"]),
            },
        )
        out = L2_pipeline.apply_qc(ds, qc_config)
        self.assertEqual(int(out["Fco2_QCFlag"].sum()), 0)
        self.assertEqual(int(out["Fco2"].isnull().sum()), 0)


if __name__ == "__main__":
    unittest.main()
