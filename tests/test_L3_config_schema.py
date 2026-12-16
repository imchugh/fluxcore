"""Tests for services/metadata/L3_config_schema.py."""

import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from fluxcore.domain.constants import CONFIG_PATH
from fluxcore.services.metadata.L3_config_schema import (
    FLUX_CALCULATION_INPUTS,
    FluxPreference,
    GeometryPolicy,
    L3ConfigSchema,
    Provenance,
    load_L3_config,
    resolve_L3_config,
    validate_L3_config_structure,
)

# Calperum's L2 store, as of 2026-12 (name -> height attr), trimmed of the
# variables L3 ignores. Its series below are its PyFluxPro L3_autogen control
# file's, as the seeding tool drafted them.
_SOIL = {
    f"{q}_{d}{h}": -float(d.rstrip("m"))
    for q, depths in {
        "Ts": ["0.08m", "0.1m", "0.25m", "0.5m", "1m", "1.8m"],
        "Sws": ["0.1m", "0.25m", "0.5m", "1m", "1.8m"],
        "Fg": ["0.08m"],
    }.items()
    for d in depths
    for h in "abc"
}
CALPERUM = {
    **dict.fromkeys(FLUX_CALCULATION_INPUTS, 20.0),
    **{v: 20.0 for v in ("Fco2", "Fe", "Fh", "Fm", "ustar", "AH_IRGA_Av", "CO2_IRGA_Av",
                         "CO2c_IRGA_Av", "Wd_SONIC_Av", "Ws_SONIC_Av")},
    "AH_2m": 2.0, "RH_2m": 2.0, "Ta_2m": 2.0,
    "Ws_2m_Av": 2.0, "Wd_2m_Av": 2.0, "Ws_8m_Av": 8.0, "Wd_8m_Av": 8.0,
    "Fsd": 20.0, "Fsd_b": 20.0, "Fsu": 20.0, "Fld": 20.0, "Flu": 20.0, "Fn": 20.0,
    "Precip": 1.0,
    **_SOIL,
}  # fmt: skip

# The control file's [Variables], translated (Fn_4cmpt -> Fn, *_PFP fluxes
# dropped: flux_preference chooses those), minus the documented departures.
CALPERUM_PFP_SERIES = {
    "CO2": ("merge", ["CO2_IRGA_Av"]),
    "Fsd": ("merge", ["Fsd", "Fsd_b"]),
    "RH": ("merge", ["RH_2m"]),
    "Ta": ("merge", ["Ta_2m", "Ta_SONIC_Av"]),
}  # soil: from soil_arrays, which have no default
CALPERUM_DEPARTURES = {
    "AH": ("merge", ["AH_IRGA_Av", "AH_2m"]),
    "Ws": ("merge", ["Ws_SONIC_Av", "Ws_8m_Av", "Ws_2m_Av"]),
    "Wd": ("merge", ["Wd_SONIC_Av", "Wd_8m_Av", "Wd_2m_Av"]),
}


CALPERUM_ARRAYS = {
    h: {"Fg": f"Fg_0.08m{h}", "Ts": [f"Ts_0.08m{h}"], "Sws": [f"Sws_0.1m{h}"]}
    for h in "abc"
}
CALPERUM_ATTRS = {"flux_system": "TERNFLUX", "canopy_height": 3.0}
SOIL_ATTRS = {"soil_bulk_density": 1400, "soil_organic_content": 0.02}


def _irga(instrument="LI-COR LI-7500RS", start=None, end=None, **separation):
    return {"instrument": instrument, "start": start, "end": end, **separation}


def _schema(**kw):
    """A site's L3 schema; flux_preference calculated unless given."""
    return L3ConfigSchema(**{"flux_preference": "calculated", **kw})


def _resolve(schema=None, heights=CALPERUM, attrs=None, irga_history=None, **kw):
    return resolve_L3_config(
        schema or _schema(site="Calperum"),
        heights=heights,
        attrs={**CALPERUM_ATTRS, **(attrs or {})},
        irga_history=irga_history if irga_history is not None else [_irga()],
        **kw,
    )


class L3StructureTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def _write(self, name, text):
        (self.dir / name).write_text(text)
        return self.dir / name

    def test_template_validates(self):
        schema = validate_L3_config_structure(CONFIG_PATH / "L3" / "_template.yml")
        self.assertEqual(schema.series["Ws"].sources, ["Ws_SONIC_Av"])

    def test_header_only_file_is_empty(self):
        self._write("Calperum.yml", "site: Calperum\nseries:\n")
        schema = load_L3_config("Calperum", self.dir)
        self.assertEqual(schema.series, {})
        self.assertIsNone(schema.flux_preference)

    def test_missing_file_is_all_defaults(self):
        self.assertEqual(load_L3_config("Nowhere", self.dir).series, {})

    def test_site_name_must_match(self):
        self._write("Calperum.yml", "site: Yanco\n")
        with self.assertRaises(ValueError):
            load_L3_config("Calperum", self.dir)

    def test_series_needs_exactly_one_method(self):
        for bad in ({}, {"merge": ["a"], "average": ["b"]}, {"merge": []}):
            with self.assertRaises(ValidationError):
                _schema(site="X", series={"Ta": bad})

    def test_fluxes_and_soil_are_not_series(self):
        for q in ("Fco2", "Fg", "Ts", "Sws"):
            with self.assertRaises(ValidationError):
                _schema(site="X", series={q: {"merge": [f"{q}_a"]}})
        _schema(site="X", series={"Ts_0.1m": {"average": ["Ts_0.1ma"]}})

    def test_drop_ingested_names_fluxes_only(self):
        self.assertEqual(_schema(site="X").drop_ingested, [])
        self.assertEqual(_schema(site="X", drop_ingested=None).drop_ingested, [])
        with self.assertRaises(ValidationError):
            _schema(site="X", drop_ingested=["Ta"])

    def test_soil_array_structure(self):
        good = {"Fg": "Fg_0.08ma", "Ts": ["Ts_0.04ma"], "Sws": ["Sws_0.05mb"]}
        _schema(site="X", soil_arrays={"a": good})
        for bad in (
            {**good, "Ts": []},  # no sensor
            {**good, "Ts": ["Sws_0.05ma"]},  # wrong quantity
            {**good, "Fg": ["Fg_0.08ma"]},  # one plate, not a list
            {**good, "Ta": ["Ta_2m"]},  # unknown slot
        ):
            with self.assertRaises(ValidationError):
                _schema(site="X", soil_arrays={"a": bad})
        with self.assertRaises(ValidationError):  # a plate in two arrays
            _schema(site="X", soil_arrays={"a": good, "b": good})

    def test_site_facts_not_configurable(self):
        for key in ("massman", "soil"):
            with self.assertRaises(ValidationError):
                _schema(site="X", **{key: {}})

    def test_unknown_key_rejected(self):
        with self.assertRaises(ValidationError):
            _schema(site="X", CalculateFluxes=True)


class L3ResolutionTestCase(unittest.TestCase):
    def test_calperum_resolves(self):
        series = {
            k: {method: sources}
            for k, (method, sources) in {
                **CALPERUM_PFP_SERIES,
                **CALPERUM_DEPARTURES,
            }.items()
        }
        schema = _schema(
            site="Calperum",
            soil_arrays=CALPERUM_ARRAYS,
            series=series,
            co2={"Ta": ["Ta_SONIC_Av", "Ta_2m"]},
        )
        cfg = _resolve(schema)
        got = {k: (s.method, s.sources) for k, s in cfg.series.items()}
        self.assertEqual(got, {**CALPERUM_PFP_SERIES, **CALPERUM_DEPARTURES})
        self.assertEqual(cfg.co2_ta, ("Ta_SONIC_Av", "Ta_2m"))
        self.assertEqual(cfg.flux_preference, FluxPreference.CALCULATED)
        self.assertTrue(cfg.calculate_fluxes)
        self.assertAlmostEqual(cfg.zmd, 18.02)
        self.assertEqual(cfg.zmd_source, Provenance.DERIVED)
        (period,) = cfg.irga_periods
        self.assertAlmostEqual(period.lateral_separation, (0.1**2 * 2) ** 0.5)
        self.assertEqual(period.separation_source, Provenance.DEFAULT)
        self.assertTrue(period.apply_wpl)
        self.assertEqual(
            cfg.defaulted, ["separation (LI-COR LI-7500RS, ... to ...)", "soil"]
        )

    def test_no_soil_default(self):
        log = "fluxcore.services.metadata.L3_config_schema"
        with self.assertLogs(log, level="WARNING") as cm:
            cfg = _resolve()
        self.assertIn("no soil_arrays", cm.output[0])
        self.assertEqual(cfg.soil_arrays, {})
        self.assertFalse(set(cfg.series) & {"Fg", "Ts", "Sws", "Ts_0.08m"})
        self.assertNotIn("soil", cfg.defaulted)  # nothing to correct

    def test_soil_arrays_carried_and_checked(self):
        log = "fluxcore.services.metadata.L3_config_schema"
        two = {h: CALPERUM_ARRAYS[h] for h in "ab"}
        with self.assertLogs(log, level="WARNING") as cm:
            cfg = _resolve(_schema(site="Calperum", soil_arrays=two))
        self.assertIn("Fg_0.08mc", cm.output[0])  # plate c in no array
        self.assertEqual(cfg.soil_arrays["b"].Sws, ["Sws_0.1mb"])
        bad = {"a": {**CALPERUM_ARRAYS["a"], "Ts": ["Ts_0.04ma"]}}
        with self.assertRaises(ValueError):  # not in the store
            _resolve(_schema(site="Calperum", soil_arrays=bad))

    def test_series_are_only_the_sites(self):
        schema = _schema(site="Calperum", series={"Ws": {"merge": ["Ws_SONIC_Av"]}})
        cfg = _resolve(schema)
        self.assertEqual(list(cfg.series), ["Ws"])  # no default series
        self.assertEqual(cfg.co2_ta, ())  # no co2 entry: no calculated CO2

    def test_co2_ta_checked(self):
        with self.assertRaises(ValidationError):
            _schema(site="X", co2={"Ta": ["AH_2m"]})  # not a temperature
        with self.assertRaises(ValidationError):
            _schema(site="X", co2={"Ta": []})
        with self.assertRaises(ValueError):  # not in the store
            _resolve(_schema(site="Calperum", co2={"Ta": ["Ta_30m"]}))

    def test_unknown_series_source_raises(self):
        schema = _schema(site="Calperum", series={"Ws": {"merge": ["Ws_99m_Av"]}})
        with self.assertRaises(ValueError):
            _resolve(schema)

    def test_flux_preference_required_where_fluxes_exist(self):
        with self.assertRaises(ValueError):
            _resolve(L3ConfigSchema(site="Calperum"))
        self.assertEqual(
            _resolve(
                _schema(site="Calperum", flux_preference="ingested")
            ).flux_preference,
            FluxPreference.INGESTED,
        )
        no_fluxes = {
            k: v for k, v in CALPERUM.items()
            if k not in ("UxC", "Fco2", "Fe", "Fh", "Fm", "ustar")
        }  # fmt: skip
        cfg = resolve_L3_config(
            L3ConfigSchema(site="Calperum"), heights=no_fluxes, attrs=CALPERUM_ATTRS
        )
        self.assertIsNone(cfg.flux_preference)

    def test_range_check_only_for_calculated_outputs(self):
        with self.assertRaises(ValidationError):
            _schema(site="X", range_check={"Ta": {"lower": 0, "upper": 1}})
        cfg = _resolve(
            _schema(site="Calperum", range_check={"Fh": {"lower": -1, "upper": 1}})
        )
        self.assertEqual(cfg.range_check["Fh"], (-1.0, 1.0, "site"))
        self.assertEqual(cfg.range_check["Fg"][2], "L3 default")
        self.assertEqual(cfg.range_check["Fe"][2], "L2 default")

    def test_zmd_height_variable_recorded(self):
        self.assertEqual(_resolve().zmd_height_from, "Fco2")

    def test_no_covariances_no_calculation_no_geometry(self):
        heights = {k: v for k, v in CALPERUM.items() if k != "UxC"}
        cfg = _resolve(
            heights=heights,
            irga_history=[_irga("Acme Gas Sniffer")],
            geometry_policy=GeometryPolicy.FORBID,
        )
        self.assertFalse(cfg.calculate_fluxes)
        self.assertIsNone(cfg.zmd)
        self.assertEqual(cfg.irga_periods, [])

    def test_geometry_policy(self):
        _resolve(geometry_policy=GeometryPolicy.ALLOW)
        with self.assertLogs(
            "fluxcore.services.metadata.L3_config_schema", level="WARNING"
        ):
            _resolve(geometry_policy=GeometryPolicy.FLAG)
        with self.assertRaises(ValueError):
            _resolve(geometry_policy=GeometryPolicy.FORBID)
        # Without soil arrays there's no storage correction, so no soil default.
        _resolve(
            irga_history=[_irga(north_separation=0.1, east_separation=0.0)],
            geometry_policy=GeometryPolicy.FORBID,
        )

    def test_separation_from_history_per_period(self):
        cfg = _resolve(
            irga_history=[
                _irga("LI-COR LI-7500A", end="2020-01-01T00:00:00"),
                _irga(
                    start="2020-01-01T00:30:00",
                    north_separation=0.0,
                    east_separation=0.2,
                ),
            ]
        )
        old, new = cfg.irga_periods
        self.assertEqual(old.separation_source, Provenance.DEFAULT)
        self.assertEqual(new.separation_source, Provenance.METADATA)
        self.assertAlmostEqual(new.lateral_separation, 0.2)
        self.assertEqual(
            cfg.defaulted,
            ["separation (LI-COR LI-7500A, ... to 2020-01-01T00:00:00)"],
        )

    def test_integrated_instrument_has_zero_separation(self):
        cfg = _resolve(
            irga_history=[_irga("Campbell Scientific IRGASON")],
            geometry_policy=GeometryPolicy.FORBID,
        )
        (period,) = cfg.irga_periods
        self.assertEqual(period.lateral_separation, 0.0)
        self.assertEqual(period.separation_source, Provenance.INSTRUMENT)

    def test_wpl_off_for_closed_path_irgas(self):
        cfg = _resolve(irga_history=[_irga("Campbell Scientific EC155")])
        self.assertFalse(cfg.irga_periods[0].apply_wpl)

    def test_unknown_irga_raises_when_calculating(self):
        with self.assertRaises(ValueError):
            _resolve(irga_history=[_irga("Acme Gas Sniffer")])
        with self.assertRaises(ValueError):
            _resolve(irga_history=[])

    def test_no_canopy_height_defaults_zmd(self):
        cfg = _resolve(attrs={"canopy_height": None})
        self.assertEqual((cfg.zmd, cfg.zmd_source), (20.0, Provenance.DEFAULT))
        self.assertIn("zmd", cfg.defaulted)

    def test_soil_from_store_attrs(self):
        schema = _schema(site="Calperum", soil_arrays=CALPERUM_ARRAYS)
        cfg = _resolve(schema, attrs=SOIL_ATTRS)
        self.assertEqual(
            (cfg.soil.bulk_density, cfg.soil.organic_content), (1400, 0.02)
        )
        self.assertEqual(cfg.soil.source, Provenance.METADATA)
        self.assertNotIn("soil", cfg.defaulted)

    def test_soil_defaults_fall_under_the_policy(self):
        schema = _schema(site="Calperum", soil_arrays=CALPERUM_ARRAYS)
        geometry = [_irga(north_separation=0.1, east_separation=0.0)]
        with self.assertRaises(ValueError):
            _resolve(
                schema, irga_history=geometry, geometry_policy=GeometryPolicy.FORBID
            )
        with self.assertLogs(
            "fluxcore.services.metadata.L3_config_schema", level="WARNING"
        ):
            _resolve(schema, irga_history=geometry, geometry_policy=GeometryPolicy.FLAG)
        _resolve(
            schema,
            attrs=SOIL_ATTRS,
            irga_history=geometry,
            geometry_policy=GeometryPolicy.FORBID,
        )

    def test_vertical_separation_is_recorded(self):
        cfg = _resolve(
            irga_history=[
                _irga(
                    north_separation=0.1, east_separation=0.0, vertical_separation=-0.03
                )
            ]
        )
        self.assertEqual(cfg.irga_periods[0].vertical_separation, -0.03)
        self.assertIsNone(_resolve().irga_periods[0].vertical_separation)

    def test_partial_soil_attrs_default_both(self):
        cfg = _resolve(attrs={"soil_bulk_density": 1400})
        self.assertEqual(
            (cfg.soil.bulk_density, cfg.soil.organic_content), (1600, 0.01)
        )
        self.assertEqual(cfg.soil.source, Provenance.DEFAULT)


if __name__ == "__main__":
    unittest.main()
