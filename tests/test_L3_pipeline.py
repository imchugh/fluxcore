"""Tests for orchestration/L3_pipeline.py, on a small synthetic L2 Dataset."""

import unittest

import numpy as np
import pandas as pd
import xarray as xr

from fluxcore.domain.flags import FLAG_CODES
from fluxcore.orchestration import L3_pipeline
from fluxcore.services.data import calculations as calc
from fluxcore.services.metadata.L3_config_schema import (
    FLUX_CALCULATION_INPUTS,
    L3ConfigSchema,
    load_L3_defaults,
    resolve_L3_config_from_dataset,
)

N = 8
FALLBACK = FLAG_CODES["fallback"]
MISSING = FLAG_CODES["missing"]
DROPPED = FLAG_CODES["soil_array_dropped"]


def _history(instrument, role=None):
    return [
        {
            "role": role,
            "periods": [{"instrument": instrument, "start": None, "end": None}],
        }
    ]


def _l2(**overrides) -> xr.Dataset:
    """A TERNFLUX-like L2 store: 8 half-hours of steady daytime turbulence."""
    rng = np.random.default_rng(0)
    base = {
        "Ux_SONIC_Av": 3.0, "Uy_SONIC_Av": 1.0, "Uz_SONIC_Av": 0.1,
        "Ux_SONIC_Sd": 1.0, "Uy_SONIC_Sd": 0.9, "Uz_SONIC_Sd": 0.4,
        "UxUy": 0.05, "UxUz": -0.12, "UyUz": -0.04,
        "UxT": -0.05, "UyT": -0.02, "UzT": 0.15,
        "UxA": -0.002, "UyA": -0.001, "UzA": 0.06,
        "UxC": 0.01, "UyC": 0.005, "UzC": -1.0,
        "Tv_SONIC_Av": 26.0, "ps": 100.0,
        "AH_IRGA_Av": 10.0, "CO2c_IRGA_Av": 720.0, "CO2_IRGA_Av": 400.0,
        "Ta_2m": 25.0,
        "Fco2": -9.0, "Fe": 150.0, "Fh": 180.0, "Fm": 0.15, "ustar": 0.35,
        "Fn": 400.0,
        "Fg_0.08ma": 50.0, "Fg_0.08mb": 40.0,
        "Ts_0.04ma": 20.0, "Ts_0.04mb": 25.0,
        "Sws_0.05ma": 0.2, "Sws_0.05mb": 0.3,
    }  # fmt: skip
    data = {}
    for name, value in base.items():
        values = np.full(N, value, dtype=float)
        if name.startswith(("Ux", "Uy", "Uz")) and "SONIC" not in name:
            values = values * (1 + 0.05 * rng.standard_normal(N))
        data[name] = values
    for name in ("Ts_0.04ma", "Ts_0.04mb"):
        data[name] = data[name] + 0.5 * np.arange(N)  # warming 0.5 K per record
    data.update(overrides)

    time = pd.date_range("2025-01-01 10:00", periods=N, freq="30min")
    ds = xr.Dataset(coords={"time": time, "latitude": [-34.0], "longitude": [140.6]})
    for name, values in data.items():
        height = (
            -float(name.split("_")[1].rstrip("mab"))
            if name[:2] in ("Fg", "Ts", "Sw")
            else (2.0 if name.endswith("_2m") else 20.0)
        )
        ds[name] = (("time", "latitude", "longitude"), np.reshape(values, (N, 1, 1)))
        ds[name].attrs = {"height": height, "statistic_type": "average"}
    ds["Ux_SONIC_Av"].attrs["instrument_history"] = _history(
        "Campbell Scientific CSAT3B"
    )
    ds["UxC"].attrs["instrument_history"] = [
        *_history("Campbell Scientific CSAT3B", "sonic_anemometer"),
        *_history("LI-COR LI-7500RS", "irga"),
    ]
    ds.attrs = {"time_step": 30, "flux_system": "TERNFLUX", "canopy_height": 3.0}
    return ds


ARRAYS = {
    "a": {"Fg": "Fg_0.08ma", "Ts": ["Ts_0.04ma", "Ts_0.04mb"], "Sws": ["Sws_0.05ma"]},
    "b": {"Fg": "Fg_0.08mb", "Ts": ["Ts_0.04mb"], "Sws": ["Sws_0.05mb"]},
}


# What the seeding tool drafts for the fixture.
SERIES = {
    "Ta": {"merge": ["Ta_2m", "Ta_SONIC_Av"]},
    "AH": {"merge": ["AH_IRGA_Av"]},
    "CO2": {"merge": ["CO2_IRGA_Av"]},
}
CO2 = {"Ta": ["Ta_SONIC_Av", "Ta_2m"]}


def _run(ds=None, **schema):
    ds = _l2() if ds is None else ds
    schema = L3ConfigSchema(
        site="Test",
        **{
            "flux_preference": "calculated",
            "soil_arrays": ARRAYS,
            "series": SERIES,
            "co2": CO2,
            **schema,
        },
    )
    defaults = load_L3_defaults()
    config = resolve_L3_config_from_dataset(schema, ds, defaults=defaults)
    return L3_pipeline.apply_l3(ds, config, defaults), config


def _v(ds, name):
    return ds[name].values.ravel()


class L3PipelineTestCase(unittest.TestCase):
    def test_inputs_fixture_is_complete(self):
        self.assertTrue(set(FLUX_CALCULATION_INPUTS) <= set(_l2().data_vars))

    def test_ta_merges_sonic_as_fallback(self):
        Ta = np.full(N, 25.0)
        Ta[2] = np.nan
        out, _ = _run(_l2(Ta_2m=Ta))
        flags = _v(out, "Ta_QCFlag")
        self.assertEqual(flags[2], FALLBACK)
        self.assertEqual(set(flags[[0, 1, 3]]), {0})
        # Ta from Tv: a little below the virtual temperature (26 degC).
        self.assertTrue(24.0 < _v(out, "Ta")[2] < 26.0)
        self.assertIn("Ta_SONIC_Av", out)

    def test_calculated_fluxes_preferred_ingested_fills(self):
        UzT = _l2()["UzT"].values.ravel().copy()
        UzT[4] = np.nan
        out, _ = _run(_l2(UzT=UzT))
        Fh, flags = _v(out, "Fh"), _v(out, "Fh_QCFlag")
        self.assertEqual(flags[4], FALLBACK)
        self.assertEqual(Fh[4], 180.0)  # the logger's flux fills the gap
        self.assertTrue(np.all(flags[[0, 1, 2, 3, 5, 6, 7]] == 0))
        self.assertFalse(np.allclose(Fh[[0, 1]], 180.0))  # calculated elsewhere
        # Physically sane: daytime upward heat, downward CO2.
        self.assertTrue(np.all(Fh[~np.isnan(Fh)] > 0))
        self.assertTrue(np.all(_v(out, "Fco2") < 0))

    def test_dropped_ingested_flux_never_fills(self):
        UzC = _l2()["UzC"].values.ravel().copy()
        UzC[4] = np.nan
        out, config = _run(_l2(UzC=UzC), drop_ingested=["Fe", "Fco2"])
        self.assertEqual(config.drop_ingested, ("Fco2", "Fe"))
        Fco2, flags = _v(out, "Fco2"), _v(out, "Fco2_QCFlag")
        self.assertTrue(np.isnan(Fco2[4]))
        self.assertEqual(flags[4], MISSING)
        self.assertEqual(out["Fco2"].attrs["l3_merge"], "calculated")
        self.assertEqual(out.attrs["l3_drop_ingested"], "Fco2, Fe")
        # Fluxes not listed still fill from the logger.
        self.assertEqual(out["Fh"].attrs["l3_merge"], "calculated, ingested")

    def test_L2_qc_attrs_not_carried_into_L3(self):
        ds = _l2()
        ds["Fh"].attrs.update(range_check="-100,600", linear_correction=",,1.1,0")
        out, _ = _run(ds, flux_preference="ingested")
        self.assertNotIn("range_check", out["Fh"].attrs)
        self.assertNotIn("linear_correction", out["Fh"].attrs)

    def test_ingested_preference_keeps_logger_fluxes(self):
        out, _ = _run(flux_preference="ingested")
        np.testing.assert_array_equal(_v(out, "Fh"), np.full(N, 180.0))

    def test_wpl_off_for_closed_path(self):
        open_path, _ = _run()
        ds = _l2()
        ds["UxC"].attrs["instrument_history"] = [
            *_history("Campbell Scientific CSAT3B", "sonic_anemometer"),
            *_history("Campbell Scientific EC155", "irga"),
        ]
        closed, config = _run(ds)
        self.assertFalse(config.irga_periods[0].apply_wpl)
        # WPL adds a positive density term to the (negative) daytime CO2 flux.
        self.assertTrue(np.all(_v(closed, "Fco2") < _v(open_path, "Fco2")))

    def test_soil_storage_per_plate_and_fallback(self):
        Ts_a = _l2()["Ts_0.04ma"].values.ravel().copy()
        Ts_a[3] = np.nan  # array a's own sensor drops out for one record
        out, config = _run(_l2(**{"Ts_0.04ma": Ts_a}))
        Fg, flags = _v(out, "Fg"), _v(out, "Fg_QCFlag")

        def storage(Ts, Sws):
            return calc.calculate_soil_heat_storage(
                Ts=Ts,
                Sws=Sws,
                depth=0.08,
                bulk_density=config.soil.bulk_density,
                organic_content=config.soil.organic_content,
                interval_seconds=1800,
            )

        Ts_b = _l2()["Ts_0.04mb"].values.ravel()
        a = 50.0 + storage(Ts_b, 0.2)[3]  # b's own record, not a spliced one
        b = 40.0 + storage(Ts_b, 0.3)[3]
        self.assertAlmostEqual(Fg[3], (a + b) / 2)
        self.assertEqual(flags[3], FALLBACK)
        self.assertEqual(flags[2], 0)
        # The first record has no predecessor: no storage, so both arrays drop.
        self.assertEqual(flags[0], DROPPED)
        self.assertTrue(np.isnan(Fg[0]))

    def test_array_without_sws_drops_out(self):
        Sws_b = np.full(N, 0.3)
        Sws_b[5] = np.nan
        out, _ = _run(_l2(**{"Sws_0.05mb": Sws_b}))
        Fg, flags = _v(out, "Fg"), _v(out, "Fg_QCFlag")
        self.assertEqual(flags[5], DROPPED)
        full, _ = _run()
        self.assertNotAlmostEqual(Fg[5], _v(full, "Fg")[5])  # only array a left
        self.assertTrue(np.isfinite(Fg[5]))

    def test_no_storage_correction_averages_plates(self):
        out, _ = _run(correct_fg_for_storage=False)
        np.testing.assert_allclose(_v(out, "Fg"), 45.0)
        np.testing.assert_allclose(_v(out, "Fa"), 400.0 - 45.0)

    def test_no_soil_arrays_no_soil_outputs(self):
        out, _ = _run(soil_arrays={})
        for name in ("Fg", "Ts", "Sws", "Fa"):
            self.assertNotIn(name, out)

    def test_ingested_values_not_range_checked_again(self):
        # Checked at L2 against the site's own ranges.
        out, _ = _run(_l2(Fh=np.full(N, 5000.0)), flux_preference="ingested")
        np.testing.assert_array_equal(_v(out, "Fh"), np.full(N, 5000.0))

    def test_calculated_value_out_of_range_rejected(self):
        bounds = {"Fh": {"lower": 1e6, "upper": 2e6}}  # every calculated Fh fails
        out, config = _run(range_check=bounds)
        self.assertEqual(config.range_check["Fh"], (1e6, 2e6, "site"))
        # The ingested Fh fills, as for any missing calculated value.
        np.testing.assert_array_equal(_v(out, "Fh"), np.full(N, 180.0))
        self.assertTrue(np.all(_v(out, "Fh_QCFlag") == FALLBACK))
        self.assertEqual(
            out["Fh"].attrs["l3_range_check"], "1000000.0,2000000.0 (site)"
        )
        # Nothing to fill: the rejection's own code stays.
        out, _ = _run(range_check=bounds, drop_ingested=["Fh"])
        self.assertTrue(np.all(np.isnan(_v(out, "Fh"))))
        self.assertTrue(np.all(_v(out, "Fh_QCFlag") == FLAG_CODES["L3_range_check"]))

    def test_merged_series_not_range_checked(self):
        _, config = _run()
        self.assertNotIn("Ta", config.range_check)
        self.assertEqual(config.range_check["Fg"], (-300.0, 400.0, "L3 default"))

    def _derived_co2(self, **overrides):
        ds = _l2(**overrides)
        ds["CO2_IRGA_Av"].attrs["instrument_history"] = [
            {
                "role": None,
                "periods": [
                    {
                        "instrument": "LI-COR LI-7500RS",
                        "start": None,
                        "end": None,
                        "calculated_from": ["CO2c_IRGA_Av", "Ta_2m", "ps"],
                    }
                ],
            }
        ]
        return ds

    def test_co2_dry_mole_fraction_replaces_l1s(self):
        # The EC-height probe (20 m, as the IRGA) first; then the sonic, then
        # the 2 m probe (further off than the tolerance).
        Ta_20m = np.full(N, 23.0)
        Ta_20m[[3, 5]] = np.nan
        Tv = np.full(N, 26.0)
        Tv[5] = np.nan
        out, _ = _run(
            self._derived_co2(Ta_20m=Ta_20m, Ta_2m=np.full(N, 25.0), Tv_SONIC_Av=Tv),
            co2={"Ta": ["Ta_20m", "Ta_SONIC_Av", "Ta_2m"]},
        )
        co2, flags = _v(out, "CO2_IRGA_Av"), _v(out, "CO2_IRGA_Av_QCFlag")
        Ta = np.full(N, 23.0)
        Ta[3] = _v(out, "Ta_SONIC_Av")[3]
        Ta[5] = 25.0  # neither probe at EC height nor sonic: the 2 m probe
        VP = calc.calculate_VP_from_AH(AH=10.0, Ta=Ta)
        np.testing.assert_allclose(
            co2,
            calc.calculate_CO2_dry_mole_fraction(CO2c=720.0, Ta=Ta, ps=100.0, VP=VP),
        )
        self.assertEqual(flags[3], FALLBACK)
        self.assertEqual(flags[5], FALLBACK)
        self.assertEqual(set(flags[[0, 1, 2, 4, 6, 7]]), {0})
        # Dry: above the moist-air mole fraction L1 derived.
        moist = calc.calculate_CO2_mole_fraction(CO2c=720.0, Ta=Ta, ps=100.0)
        self.assertTrue(np.all(co2 > moist))
        np.testing.assert_allclose(_v(out, "CO2"), co2)
        self.assertIn(
            "Ta_20m, then Ta_SONIC_Av, then Ta_2m", out["CO2"].attrs["l3_calculation"]
        )

    def test_logged_co2_kept_and_gap_filled(self):
        logged = np.full(N, 400.0)
        logged[2] = np.nan
        out, _ = _run(_l2(CO2_IRGA_Av=logged))  # no calculated_from: logged
        co2, flags = _v(out, "CO2_IRGA_Av"), _v(out, "CO2_IRGA_Av_QCFlag")
        self.assertEqual(co2[0], 400.0)
        self.assertEqual(flags[2], FALLBACK)
        self.assertTrue(np.isfinite(co2[2]))

    def test_no_co2_entry_no_calculated_co2(self):
        out, _ = _run(self._derived_co2(), co2=None)
        # L1's moist value passes through untouched; nothing L3 calculated.
        self.assertNotIn("l3_calculation", out["CO2_IRGA_Av"].attrs)
        self.assertNotIn("CO2_IRGA_Av_QCFlag", out)

    def test_only_listed_series_are_built(self):
        out, _ = _run(series={"AH": {"merge": ["AH_IRGA_Av"]}})
        self.assertNotIn("Ta", out)
        # No Ta series: no calculated fluxes, so the logger's are used.
        self.assertEqual(out["Fco2"].attrs["l3_merge"], "ingested")

    def test_provenance_attrs(self):
        out, _ = _run()
        self.assertEqual(out.attrs["l3_flux_preference"], "calculated")
        self.assertEqual(out.attrs["l3_zmd_height_from"], "Fco2")
        self.assertIn("separation", out.attrs["l3_defaulted"])
        self.assertEqual(out["Fh_QCFlag"].attrs["flag_meanings"].split()[0], "good")

    def test_unknown_sonic_raises(self):
        ds = _l2()
        ds["Ux_SONIC_Av"].attrs["instrument_history"] = _history("Acme Sonic")
        with self.assertRaises(ValueError):
            _run(ds)


if __name__ == "__main__":
    unittest.main()
