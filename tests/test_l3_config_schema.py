"""Tests for services/metadata/l3_config_schema.py."""

import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from fluxcore.domain.constants import CONFIG_PATH
from fluxcore.services.metadata.l3_config_schema import (
    FLUX_CALCULATION_INPUTS,
    FluxPreference,
    GeometryPolicy,
    L3ConfigSchema,
    MassmanSpec,
    Provenance,
    load_l3_config,
    resolve_l3_config,
    validate_l3_config_structure,
)

# Calperum's L2 store, as of 2026-12 (name -> height attr), trimmed of the
# variables L3 ignores. Used to check the defaults reproduce its PyFluxPro
# L3_autogen control file.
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
    **{
        f"{q}{suffix}": ("average", [f"{q}_{d}{h}" for h in "abc"])
        for q, depths in {
            "Ts": ["0.08m", "0.1m", "0.25m", "0.5m", "1m", "1.8m"],
            "Sws": ["0.1m", "0.25m", "0.5m", "1m", "1.8m"],
            "Fg": ["0.08m"],
        }.items()
        for d in depths
        for suffix in ([f"_{d}", ""] if d == depths[0] else [f"_{d}"])
    },
}
CALPERUM_DEPARTURES = {
    "AH": ("merge", ["AH_IRGA_Av", "AH_2m"]),
    "Ws": ("merge", ["Ws_SONIC_Av", "Ws_8m_Av", "Ws_2m_Av"]),
    "Wd": ("merge", ["Wd_SONIC_Av", "Wd_8m_Av", "Wd_2m_Av"]),
}


def _resolve(schema=None, heights=CALPERUM, **kwargs):
    kwargs.setdefault("flux_system", "TERNFLUX")
    kwargs.setdefault("canopy_height", 3.0)
    kwargs.setdefault("irga_instruments", {"LI-COR LI-7500RS"})
    return resolve_l3_config(
        schema or L3ConfigSchema(site="Calperum"), heights=heights, **kwargs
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
        schema = validate_l3_config_structure(CONFIG_PATH / "l3" / "_template.yml")
        self.assertEqual(schema.series["Ws"].sources, ["Ws_SONIC_Av"])

    def test_header_only_file_is_empty(self):
        self._write("Calperum.yml", "site: Calperum\nseries:\n")
        schema = load_l3_config("Calperum", self.dir)
        self.assertEqual(schema.series, {})
        self.assertIsNone(schema.flux_preference)

    def test_missing_file_is_all_defaults(self):
        self.assertEqual(load_l3_config("Nowhere", self.dir).series, {})

    def test_site_name_must_match(self):
        self._write("Calperum.yml", "site: Yanco\n")
        with self.assertRaises(ValueError):
            load_l3_config("Calperum", self.dir)

    def test_series_needs_exactly_one_method(self):
        for bad in ({}, {"merge": ["a"], "average": ["b"]}, {"merge": []}):
            with self.assertRaises(ValidationError):
                L3ConfigSchema(site="X", series={"Ta": bad})

    def test_fluxes_are_not_series(self):
        with self.assertRaises(ValidationError):
            L3ConfigSchema(site="X", series={"Fco2": {"merge": ["Fco2"]}})

    def test_separations_together(self):
        with self.assertRaises(ValidationError):
            MassmanSpec(north_separation=0.1)

    def test_unknown_key_rejected(self):
        with self.assertRaises(ValidationError):
            L3ConfigSchema(site="X", CalculateFluxes=True)


class L3ResolutionTestCase(unittest.TestCase):
    def test_calperum_defaults_reproduce_control_file(self):
        cfg = _resolve()
        got = {k: (s.method, s.sources) for k, s in cfg.series.items()}
        self.assertEqual(got, {**CALPERUM_PFP_SERIES, **CALPERUM_DEPARTURES})
        self.assertEqual(cfg.flux_preference, FluxPreference.CALCULATED)
        self.assertTrue(cfg.calculate_fluxes)
        self.assertAlmostEqual(cfg.massman.zmd, 18.02)
        self.assertAlmostEqual(cfg.massman.lateral_separation, (0.1**2 * 2) ** 0.5)
        self.assertEqual(cfg.massman.provenance["zmd"], Provenance.DERIVED)
        self.assertEqual(cfg.defaulted, ["massman.separation", "soil"])

    def test_site_series_replaces_default(self):
        schema = L3ConfigSchema(
            site="Calperum", series={"Ws": {"merge": ["Ws_SONIC_Av"]}}
        )
        self.assertEqual(_resolve(schema).series["Ws"].sources, ["Ws_SONIC_Av"])

    def test_unknown_series_source_raises(self):
        schema = L3ConfigSchema(
            site="Calperum", series={"Ws": {"merge": ["Ws_99m_Av"]}}
        )
        with self.assertRaises(ValueError):
            _resolve(schema)

    def test_flux_preference_from_flux_system(self):
        self.assertEqual(
            _resolve(flux_system="EASYFLUX").flux_preference, FluxPreference.INGESTED
        )
        with self.assertRaises(ValueError):
            _resolve(flux_system="LEGACY")
        schema = L3ConfigSchema(site="Calperum", flux_preference="ingested")
        self.assertEqual(
            _resolve(schema, flux_system="LEGACY").flux_preference,
            FluxPreference.INGESTED,
        )

    def test_no_covariances_no_calculation_no_geometry(self):
        heights = {k: v for k, v in CALPERUM.items() if k != "UxC"}
        cfg = _resolve(heights=heights, geometry_policy=GeometryPolicy.FORBID)
        self.assertFalse(cfg.calculate_fluxes)
        self.assertIsNone(cfg.massman)

    def test_geometry_policy(self):
        _resolve(geometry_policy=GeometryPolicy.ALLOW)
        with self.assertLogs(
            "fluxcore.services.metadata.l3_config_schema", level="WARNING"
        ):
            _resolve(geometry_policy=GeometryPolicy.FLAG)
        with self.assertRaises(ValueError):
            _resolve(geometry_policy=GeometryPolicy.FORBID)

    def test_integrated_instrument_has_zero_separation(self):
        cfg = _resolve(
            irga_instruments={"Campbell Scientific IRGASON"},
            geometry_policy=GeometryPolicy.FORBID,
        )
        self.assertEqual(cfg.massman.lateral_separation, 0.0)
        self.assertEqual(cfg.massman.provenance["separation"], Provenance.INSTRUMENT)

    def test_geometry_precedence(self):
        metadata = MassmanSpec(north_separation=0.2, east_separation=0.0, zmd=17.0)
        cfg = _resolve(metadata_geometry=metadata)
        self.assertAlmostEqual(cfg.massman.lateral_separation, 0.2)
        self.assertEqual(cfg.massman.zmd, 17.0)
        self.assertEqual(cfg.massman.provenance["separation"], Provenance.METADATA)
        site = L3ConfigSchema(
            site="Calperum", massman={"north_separation": 0.0, "east_separation": 0.3}
        )
        cfg = _resolve(site, metadata_geometry=metadata)
        self.assertAlmostEqual(cfg.massman.lateral_separation, 0.3)
        self.assertEqual(cfg.massman.provenance["separation"], Provenance.SITE_CONFIG)
        self.assertEqual(cfg.massman.provenance["zmd"], Provenance.METADATA)

    def test_wpl_off_for_closed_path_irgas(self):
        cfg = _resolve(irga_instruments={"Campbell Scientific EC155"})
        self.assertEqual(cfg.apply_wpl, {"Campbell Scientific EC155": False})
        cfg = _resolve(irga_instruments={"LI-COR LI-7500A", "LI-COR LI-7500RS"})
        self.assertEqual(set(cfg.apply_wpl.values()), {True})

    def test_unknown_irga_raises_when_calculating(self):
        with self.assertRaises(ValueError):
            _resolve(irga_instruments={"Acme Gas Sniffer"})
        heights = {k: v for k, v in CALPERUM.items() if k != "UxC"}
        cfg = _resolve(heights=heights, irga_instruments={"Acme Gas Sniffer"})
        self.assertEqual(cfg.apply_wpl, {})

    def test_no_canopy_height_defaults_zmd(self):
        cfg = _resolve(canopy_height=None)
        self.assertEqual(cfg.massman.zmd, 20.0)
        self.assertIn("massman.zmd", cfg.defaulted)

    def test_site_soil_properties(self):
        schema = L3ConfigSchema(site="Calperum", soil={"bulk_density": 1400})
        cfg = _resolve(schema)
        self.assertEqual(
            (cfg.soil.bulk_density, cfg.soil.organic_content), (1400, 0.01)
        )
        self.assertEqual(cfg.soil.provenance, Provenance.SITE_CONFIG)


if __name__ == "__main__":
    unittest.main()
