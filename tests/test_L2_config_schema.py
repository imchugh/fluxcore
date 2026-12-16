"""Tests for services/metadata/L2_config_schema.py."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from pydantic import ValidationError

from fluxcore.services.metadata import L2_config_schema

VALID_YAML = """\
site: TestSite
variables:
  Ta_Av:
    range_check: {lower: -10, upper: 50}
  Fco2:
    range_check: {lower: -50, upper: 50}
    dependency_check: [Ux, Uy, Uz]
    mad_filter:
      reference_var: Fsd_Av
      window_days: 13
"""


def _site_yaml(variables_yaml, site="TestSite"):
    """A site QC file: `site` + the given (flat) variables block, nested."""
    nested = "".join(f"  {line}\n" for line in variables_yaml.splitlines())
    return f"site: {site}\nvariables:\n{nested}"


class QCConfigStructureTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp_dir.cleanup)
        self.config_dir = Path(self._tmp_dir.name)

    def _write(self, name, content):
        path = self.config_dir / name
        path.write_text(content)
        return path

    def test_valid_yaml_round_trips(self):
        self._write("TestSite.yml", VALID_YAML)
        cfg = L2_config_schema.load_qc_config("TestSite", config_dir=self.config_dir)
        self.assertEqual(cfg.site_name, "TestSite")
        self.assertIn("Ta_Av", cfg.variables)
        self.assertEqual(cfg.variables["Ta_Av"].range_check.lower, -10)
        self.assertEqual(cfg.variables["Fco2"].mad_filter.reference_var, "Fsd_Av")

    def test_site_mismatch_raises(self):
        self._write("TestSite.yml", VALID_YAML.replace("site: TestSite", "site: Other"))
        with self.assertRaises(ValueError):
            L2_config_schema.load_qc_config("TestSite", config_dir=self.config_dir)

    def test_bare_variables_is_empty_config(self):
        self._write("TestSite.yml", "site: TestSite\nvariables:\n")
        cfg = L2_config_schema.load_qc_config("TestSite", config_dir=self.config_dir)
        self.assertEqual(cfg.variables, {})

    def test_flat_variables_rejected(self):
        # The pre-2026-11 shape: variables at the top level, no site key.
        path = self._write(
            "Flat.yml", "Ta_Av:\n  range_check: {lower: -10, upper: 50}\n"
        )
        with self.assertRaises(ValidationError):
            L2_config_schema.validate_qc_config_structure(path)

    def test_paths_section_accepted_and_strict(self):
        path = self._write(
            "P.yml", "site: TestSite\npaths: {l1_dir: out, output_dir: out}\n"
        )
        schema = L2_config_schema.validate_qc_config_structure(path)
        self.assertEqual(schema.paths.l1_dir, "out")
        path = self._write("P2.yml", "site: TestSite\npaths: {l1: out}\n")
        with self.assertRaises(ValidationError):
            L2_config_schema.validate_qc_config_structure(path)

    def test_missing_file_returns_empty_config(self):
        cfg = L2_config_schema.load_qc_config("NoSuchSite", config_dir=self.config_dir)
        self.assertEqual(cfg.variables, {})

    def test_bad_range_order_raises(self):
        path = self._write(
            "Bad.yml", _site_yaml("Ta_Av:\n  range_check: {lower: 50, upper: -10}")
        )
        with self.assertRaises(ValidationError):
            L2_config_schema.validate_qc_config_structure(path)

    def test_unknown_key_rejected(self):
        path = self._write(
            "Bad2.yml", _site_yaml("Ta_Av:\n  rangecheck: {lower: -10, upper: 50}")
        )
        with self.assertRaises(ValidationError):
            L2_config_schema.validate_qc_config_structure(path)


class RangeDefaultsTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp_dir.cleanup)
        self.config_dir = Path(self._tmp_dir.name)

    def test_missing_file_returns_empty_dict(self):
        result = L2_config_schema.load_range_defaults(config_dir=self.config_dir)
        self.assertEqual(result, {})

    def test_flat_and_nested_entries_load(self):
        (self.config_dir / "_range_defaults.yml").write_text(
            "Fco2: [-50, 30]\nTa:\n  Av: [-10, 50]\n  Sd: [0, 5]\n"
        )
        result = L2_config_schema.load_range_defaults(config_dir=self.config_dir)
        self.assertEqual(result["Fco2"], [-50, 30])
        self.assertEqual(result["Ta"]["Av"], [-10, 50])

    def test_real_repo_range_defaults_file_loads(self):
        # Regression guard for the actual hand-maintained
        # configs/L2/_range_defaults.yml -- catches YAML/duplicate-key
        # errors without needing to know its exact contents.
        result = L2_config_schema.load_range_defaults()
        self.assertIn("Fco2", result)
        self.assertIn("Diag", result)
        self.assertIsInstance(result["Diag"], dict)


class ValidateVariablesTestCase(unittest.TestCase):
    def test_raises_for_all_unresolved_names(self):
        cfg = L2_config_schema.SiteQCConfig(
            site_name="TestSite",
            variables={
                "Fco2": L2_config_schema.VariableQCSpec(
                    dependency_check=["Ux", "MissingDep"],
                    mad_filter=L2_config_schema.MADFilterSpec(
                        reference_var="MissingRef"
                    ),
                ),
            },
        )
        with self.assertRaises(ValueError) as ctx:
            L2_config_schema.validate_qc_config_variables(
                cfg, available_variables={"Ux"}
            )
        msg = str(ctx.exception)
        self.assertIn("Fco2", msg)
        self.assertIn("MissingDep", msg)
        self.assertIn("MissingRef", msg)

    def test_passes_when_all_present(self):
        cfg = L2_config_schema.SiteQCConfig(
            site_name="TestSite",
            variables={
                "Ta_Av": L2_config_schema.VariableQCSpec(
                    range_check=L2_config_schema.RangeCheckSpec(lower=-10, upper=50)
                ),
            },
        )
        L2_config_schema.validate_qc_config_variables(
            cfg, available_variables={"Ta_Av"}
        )


class ResolveDefaultRangeTestCase(unittest.TestCase):
    """resolve_default_range: the Dataset-free lookup shared with the monitors."""

    def setUp(self):
        self.defaults = {
            "Fco2": [-50, 30],
            "Ta": {"Av": [-10, 50], "Sd": [0, 5]},
            "Diag": {"IRGA": [0, 500], "SONIC": [0, 400]},
        }

    def _resolve(self, name, suffix=None):
        return L2_config_schema.resolve_default_range(name, suffix, self.defaults)

    def test_flat_quantity(self):
        self.assertEqual(self._resolve("Fco2"), (-50, 30))

    def test_quality_flag_variant_does_not_inherit_quantity_range(self):
        # Fco2_QC holds logger flag codes, not flux values -- the quantity's
        # own range_defaults entry (meant for Fco2 itself) must not apply.
        self.assertIsNone(self._resolve("Fco2_QC"))

    def test_statistic_keyed_uses_suffix(self):
        self.assertEqual(self._resolve("Ta_Av", "Av"), (-10, 50))
        self.assertEqual(self._resolve("Ta_Sd", "Sd"), (0, 5))

    def test_statistic_keyed_without_suffix_is_none(self):
        self.assertIsNone(self._resolve("Ta_Av"))

    def test_qualifier_keyed(self):
        self.assertEqual(self._resolve("Diag_SONIC"), (0, 400))

    def test_unknown_quantity_and_unparseable_name_are_none(self):
        self.assertIsNone(self._resolve("Nope"))
        self.assertIsNone(self._resolve("not a name"))

    def test_station_pressure_default_follows_elevation(self):
        defaults = {"ps": {"standard_pressure_pm": 10}}
        sea = L2_config_schema.resolve_default_range("ps", None, defaults, elevation=0)
        self.assertAlmostEqual(sea[0], 91.325, places=3)
        self.assertAlmostEqual(sea[1], 111.325, places=3)
        high = L2_config_schema.resolve_default_range(
            "ps", None, defaults, elevation=1650
        )
        # ISA pressure at 1650 m is 83.0 kPa
        self.assertAlmostEqual((high[0] + high[1]) / 2, 83.0, delta=0.1)
        self.assertAlmostEqual(high[1] - high[0], 20.0)

    def test_station_pressure_default_needs_an_elevation(self):
        defaults = {"ps": {"standard_pressure_pm": 10}}
        self.assertIsNone(L2_config_schema.resolve_default_range("ps", None, defaults))

    def test_lookup_wrapper_reads_elevation_off_dataset_attrs(self):
        defaults = {"ps": {"standard_pressure_pm": 10}}
        ds = _resolve_ds(["ps"])
        ds.attrs["elevation"] = 1650.0
        lo, hi = L2_config_schema.lookup_default_range(ds, "ps", defaults)
        self.assertAlmostEqual((lo + hi) / 2, 83.0, delta=0.1)
        del ds.attrs["elevation"]
        self.assertIsNone(L2_config_schema.lookup_default_range(ds, "ps", defaults))

    def test_real_ps_default_is_elevation_derived(self):
        real = L2_config_schema.load_range_defaults()
        self.assertEqual(real["ps"], {"standard_pressure_pm": 10})

    def test_lookup_wrapper_reads_statistic_off_dataset_attrs(self):
        ds = _resolve_ds(["Ta_Av"])
        ds["Ta_Av"].attrs["statistic_type"] = "average"
        self.assertEqual(
            L2_config_schema.lookup_default_range(ds, "Ta_Av", self.defaults),
            (-10, 50),
        )


class FlagCheckSchemaTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp_dir.cleanup)
        self.path = Path(self._tmp_dir.name) / "Site.yml"

    def test_loads(self):
        self.path.write_text(
            _site_yaml("Fco2:\n  flag_check: {source: [Fco2_QC], reject: [8, 9]}")
        )
        cfg = L2_config_schema.validate_qc_config_structure(self.path)
        spec = cfg.variables["Fco2"].flag_check
        self.assertEqual(spec.source, ["Fco2_QC"])
        self.assertEqual(spec.reject, [8.0, 9.0])

    def test_empty_lists_rejected(self):
        for body in ("source: [], reject: [9]", "source: [Fco2_QC], reject: []"):
            self.path.write_text(_site_yaml(f"Fco2:\n  flag_check: {{{body}}}"))
            with self.assertRaises(ValidationError):
                L2_config_schema.validate_qc_config_structure(self.path)

    def test_missing_source_variable_fails_strict_validation(self):
        cfg = L2_config_schema.SiteQCConfig(
            site_name="TestSite",
            variables={
                "Fco2": L2_config_schema.VariableQCSpec(
                    flag_check=L2_config_schema.FlagCheckSpec(
                        source=["Fco2_QC"], reject=[9]
                    )
                ),
            },
        )
        with self.assertRaises(ValueError) as ctx:
            L2_config_schema.validate_qc_config_variables(cfg, {"Fco2"})
        self.assertIn("Fco2_QC", str(ctx.exception))


class DependencyGraphOrderTestCase(unittest.TestCase):
    def test_topological_order(self):
        cfg = L2_config_schema.SiteQCConfig(
            site_name="TestSite",
            variables={
                "A": L2_config_schema.VariableQCSpec(dependency_check=["B"]),
                "B": L2_config_schema.VariableQCSpec(dependency_check=["C"]),
                "C": L2_config_schema.VariableQCSpec(),
            },
        )
        order = cfg.dependency_graph_order()
        self.assertLess(order.index("C"), order.index("B"))
        self.assertLess(order.index("B"), order.index("A"))

    def test_cycle_raises(self):
        cfg = L2_config_schema.SiteQCConfig(
            site_name="TestSite",
            variables={
                "A": L2_config_schema.VariableQCSpec(dependency_check=["B"]),
                "B": L2_config_schema.VariableQCSpec(dependency_check=["A"]),
            },
        )
        with self.assertRaises(ValueError):
            cfg.dependency_graph_order()


class DependencyDefaultsTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp_dir.cleanup)
        self.config_dir = Path(self._tmp_dir.name)

    def test_missing_file_returns_empty_dict(self):
        result = L2_config_schema.load_dependency_defaults(config_dir=self.config_dir)
        self.assertEqual(result, {})

    def test_valid_file_loads(self):
        (self.config_dir / "_dependency_defaults.yml").write_text(
            "Diag_SONIC:\n  range_check: {lower: 0, upper: 500}\n"
            "UxA:\n  dependency_check: [Diag_SONIC]\n"
        )
        result = L2_config_schema.load_dependency_defaults(config_dir=self.config_dir)
        self.assertEqual(result["Diag_SONIC"].range_check.upper, 500)
        self.assertEqual(result["UxA"].dependency_check, ["Diag_SONIC"])

    def test_malformed_file_raises_same_as_a_site_file(self):
        (self.config_dir / "_dependency_defaults.yml").write_text(
            "UxA:\n  bogus_check: [1, 2]\n"
        )
        with self.assertRaises(ValidationError):
            L2_config_schema.load_dependency_defaults(config_dir=self.config_dir)

    def test_location_pattern_loads(self):
        (self.config_dir / "_dependency_defaults.yml").write_text(
            "RH_<location>: {dependency_check: [Ta_<location>]}\n"
        )
        result = L2_config_schema.load_dependency_defaults(config_dir=self.config_dir)
        self.assertEqual(result["RH_<location>"].dependency_check, ["Ta_<location>"])

    def test_bad_location_patterns_raise(self):
        bad = [
            # placeholder anywhere but <quantity>_<location>
            "RH_<location>_Av: {dependency_check: [Ta_<location>]}\n",
            "<location>: {dependency_check: [Ta_<location>]}\n",
            # a pattern's source must be a pattern too
            "RH_<location>: {dependency_check: [Ta_2m]}\n",
            # an exact entry can't use the placeholder
            "RH_2m: {dependency_check: [Ta_<location>]}\n",
            # a pattern holds only a dependency_check
            "RH_<location>:\n  dependency_check: [Ta_<location>]\n"
            "  range_check: {lower: 1, upper: 110}\n",
        ]
        for text in bad:
            with self.subTest(text=text):
                (self.config_dir / "_dependency_defaults.yml").write_text(text)
                with self.assertRaises(ValueError):
                    L2_config_schema.load_dependency_defaults(
                        config_dir=self.config_dir
                    )

    def test_real_repo_dependency_defaults_file_loads(self):
        # Regression guard for the actual hand-maintained
        # configs/L2/_dependency_defaults.yml.
        result = L2_config_schema.load_dependency_defaults()
        self.assertIn("UxA", result)
        self.assertIn("AH_IRGA_Av", result)
        self.assertEqual(
            result["AH_<location>"].dependency_check, ["Ta_<location>", "RH_<location>"]
        )
        # RH on its own Ta is deliberately per-site, not a network default.
        self.assertNotIn("RH_<location>", result)
        # Only dependency checks live here: no numeric bounds, and no
        # per-flux-system logger QC flag defaults (those are per-site).
        for spec in result.values():
            self.assertIsNone(spec.range_check)
            self.assertIsNone(spec.flag_check)
        self.assertNotIn("Fco2", result)


def _resolve_ds(var_names):
    """Minimal xr.Dataset with the given data_vars, no real values needed
    for resolve_qc_config's merge logic beyond variable presence."""
    idx = pd.date_range("2020-01-01", periods=3, freq="30min")
    data_vars = {name: (("time",), np.array([1.0, 2.0, 3.0])) for name in var_names}
    return xr.Dataset(data_vars, coords={"time": idx})


def _humidity_patterns():
    """The humidity-probe location patterns, as _dependency_defaults.yml has them."""
    return {
        "RH_<location>": L2_config_schema.VariableQCSpec(
            dependency_check=["Ta_<location>"]
        ),
        "AH_<location>": L2_config_schema.VariableQCSpec(
            dependency_check=["Ta_<location>", "RH_<location>"]
        ),
    }


class ResolveQCConfigTestCase(unittest.TestCase):
    def test_default_dependency_check_added_when_site_silent(self):
        ds = _resolve_ds(["Fco2", "Diag_SONIC"])
        site_config = L2_config_schema.SiteQCConfig(site_name="Test", variables={})
        defaults = {
            "Fco2": L2_config_schema.VariableQCSpec(dependency_check=["Diag_SONIC"]),
        }
        merged = L2_config_schema.resolve_qc_config(site_config, defaults, {}, ds)
        self.assertEqual(merged.variables["Fco2"].dependency_check, ["Diag_SONIC"])

    def test_site_range_check_kept_default_dependency_check_still_added(self):
        ds = _resolve_ds(["Fco2", "Diag_SONIC"])
        site_config = L2_config_schema.SiteQCConfig(
            site_name="Test",
            variables={
                "Fco2": L2_config_schema.VariableQCSpec(
                    range_check=L2_config_schema.RangeCheckSpec(lower=-10, upper=10)
                ),
            },
        )
        defaults = {
            "Fco2": L2_config_schema.VariableQCSpec(dependency_check=["Diag_SONIC"]),
        }
        merged = L2_config_schema.resolve_qc_config(site_config, defaults, {}, ds)
        self.assertEqual(merged.variables["Fco2"].range_check.lower, -10)
        self.assertEqual(merged.variables["Fco2"].dependency_check, ["Diag_SONIC"])

    def test_site_dependency_check_kept_range_default_still_added(self):
        ds = _resolve_ds(["Fco2"])
        site_config = L2_config_schema.SiteQCConfig(
            site_name="Test",
            variables={
                "Fco2": L2_config_schema.VariableQCSpec(dependency_check=["Something"]),
            },
        )
        range_defaults = {"Fco2": [-50, 30]}
        merged = L2_config_schema.resolve_qc_config(site_config, {}, range_defaults, ds)
        self.assertEqual(merged.variables["Fco2"].dependency_check, ["Something"])
        self.assertEqual(merged.variables["Fco2"].range_check.lower, -50)
        self.assertEqual(merged.variables["Fco2"].range_check.upper, 30)

    def test_average_ah_depends_on_its_own_ta_and_rh(self):
        ds = _resolve_ds(["AH_2m", "Ta_2m", "RH_2m", "Ta_4m", "AH_IRGA_Av"])
        site_config = L2_config_schema.SiteQCConfig(site_name="Test", variables={})
        merged = L2_config_schema.resolve_qc_config(
            site_config, _humidity_patterns(), {}, ds
        )
        self.assertEqual(merged.variables["AH_2m"].dependency_check, ["Ta_2m", "RH_2m"])
        # No Ta_IRGA/RH_IRGA companions, and IRGA names never match: nothing attaches.
        self.assertNotIn("AH_IRGA_Av", merged.variables)

    def test_rh_depends_on_its_own_ta(self):
        ds = _resolve_ds(["RH_2m", "Ta_2m", "RH_4m2", "Ta_4m2", "RH_IRGA_Av"])
        site_config = L2_config_schema.SiteQCConfig(site_name="Test", variables={})
        merged = L2_config_schema.resolve_qc_config(
            site_config, _humidity_patterns(), {}, ds
        )
        self.assertEqual(merged.variables["RH_2m"].dependency_check, ["Ta_2m"])
        self.assertEqual(merged.variables["RH_4m2"].dependency_check, ["Ta_4m2"])
        self.assertNotIn("RH_IRGA_Av", merged.variables)
        # Ta has no pattern of its own.
        self.assertNotIn("Ta_2m", merged.variables)

    def test_pattern_dependency_is_existence_gated(self):
        ds = _resolve_ds(["AH_36m", "Ta_36m", "RH_7m"])
        site_config = L2_config_schema.SiteQCConfig(site_name="Test", variables={})
        merged = L2_config_schema.resolve_qc_config(
            site_config, _humidity_patterns(), {}, ds
        )
        self.assertEqual(merged.variables["AH_36m"].dependency_check, ["Ta_36m"])
        # No Ta_7m: the whole pattern entry collapses.
        self.assertNotIn("RH_7m", merged.variables)

    def test_site_and_exact_default_override_a_pattern(self):
        ds = _resolve_ds(["AH_2m", "RH_2m", "Ta_2m", "Diag_SONIC"])
        site_config = L2_config_schema.SiteQCConfig(
            site_name="Test",
            variables={
                "AH_2m": L2_config_schema.VariableQCSpec(
                    dependency_check=["Diag_SONIC"]
                )
            },
        )
        defaults = {
            **_humidity_patterns(),
            "RH_2m": L2_config_schema.VariableQCSpec(dependency_check=["Diag_SONIC"]),
        }
        merged = L2_config_schema.resolve_qc_config(site_config, defaults, {}, ds)
        self.assertEqual(merged.variables["AH_2m"].dependency_check, ["Diag_SONIC"])
        self.assertEqual(merged.variables["RH_2m"].dependency_check, ["Diag_SONIC"])

    def test_no_pattern_no_humidity_dependency(self):
        # The rule lives only in the defaults file, never in code.
        ds = _resolve_ds(["AH_2m", "Ta_2m", "RH_2m"])
        site_config = L2_config_schema.SiteQCConfig(site_name="Test", variables={})
        merged = L2_config_schema.resolve_qc_config(site_config, {}, {}, ds)
        self.assertNotIn("AH_2m", merged.variables)
        self.assertNotIn("RH_2m", merged.variables)

    def test_default_entry_dropped_when_own_variable_absent(self):
        ds = _resolve_ds(["Ta_Av"])
        site_config = L2_config_schema.SiteQCConfig(site_name="Test", variables={})
        defaults = {
            "Fco2": L2_config_schema.VariableQCSpec(dependency_check=["Diag_SONIC"]),
        }
        merged = L2_config_schema.resolve_qc_config(site_config, defaults, {}, ds)
        self.assertNotIn("Fco2", merged.variables)

    def test_unavailable_dependency_source_dropped_individually(self):
        ds = _resolve_ds(["Fco2", "SigCO2_IRGA"])
        site_config = L2_config_schema.SiteQCConfig(site_name="Test", variables={})
        defaults = {
            "Fco2": L2_config_schema.VariableQCSpec(
                dependency_check=["Diag_SONIC", "SigCO2_IRGA"]
            ),
        }
        merged = L2_config_schema.resolve_qc_config(site_config, defaults, {}, ds)
        self.assertEqual(merged.variables["Fco2"].dependency_check, ["SigCO2_IRGA"])

    def test_all_dependency_sources_unavailable_collapses_whole_entry(self):
        # The CumberlandPlain / EddyPro-only shape: the dependent exists but
        # every one of its default conditionals is absent, and there's no
        # range default either -- the variable should end up untouched.
        ds = _resolve_ds(["Fco2"])
        site_config = L2_config_schema.SiteQCConfig(site_name="Test", variables={})
        defaults = {
            "Fco2": L2_config_schema.VariableQCSpec(
                dependency_check=["Diag_SONIC", "Uz_SONIC_Sd"]
            ),
        }
        merged = L2_config_schema.resolve_qc_config(site_config, defaults, {}, ds)
        self.assertNotIn("Fco2", merged.variables)

    def test_all_sources_unavailable_but_range_default_still_applies(self):
        ds = _resolve_ds(["Fco2"])
        site_config = L2_config_schema.SiteQCConfig(site_name="Test", variables={})
        defaults = {
            "Fco2": L2_config_schema.VariableQCSpec(dependency_check=["Diag_SONIC"]),
        }
        range_defaults = {"Fco2": [-50, 30]}
        merged = L2_config_schema.resolve_qc_config(
            site_config, defaults, range_defaults, ds
        )
        self.assertIn("Fco2", merged.variables)
        self.assertIsNone(merged.variables["Fco2"].dependency_check)
        self.assertEqual(merged.variables["Fco2"].range_check.lower, -50)

    def test_default_range_check_used_for_quality_flag_variable(self):
        # e.g. Diag_SONIC/Fco2_QC -- no _range_defaults.yml quantity entry;
        # the bound comes from the dependency_defaults entry itself.
        ds = _resolve_ds(["Fco2_QC"])
        site_config = L2_config_schema.SiteQCConfig(site_name="Test", variables={})
        defaults = {
            "Fco2_QC": L2_config_schema.VariableQCSpec(
                range_check=L2_config_schema.RangeCheckSpec(lower=-0.5, upper=1.5)
            ),
        }
        merged = L2_config_schema.resolve_qc_config(site_config, defaults, {}, ds)
        self.assertEqual(merged.variables["Fco2_QC"].range_check.lower, -0.5)

    def test_qcflag_and_crs_excluded_from_merge(self):
        ds = _resolve_ds(["Fco2", "Fco2_QCFlag", "crs"])
        site_config = L2_config_schema.SiteQCConfig(site_name="Test", variables={})
        merged = L2_config_schema.resolve_qc_config(site_config, {}, {}, ds)
        self.assertNotIn("Fco2_QCFlag", merged.variables)
        self.assertNotIn("crs", merged.variables)

    def test_flag_check_kept_and_source_gets_no_default_range(self):
        # Fco2_QC parses as quantity Fco2, so without gate-only handling it
        # would wrongly receive the flux range default.
        ds = _resolve_ds(["Fco2", "Fco2_QC"])
        site_config = L2_config_schema.SiteQCConfig(
            site_name="Test",
            variables={
                "Fco2": L2_config_schema.VariableQCSpec(
                    flag_check=L2_config_schema.FlagCheckSpec(
                        source=["Fco2_QC"], reject=[8, 9]
                    )
                ),
            },
        )
        merged = L2_config_schema.resolve_qc_config(
            site_config, {}, {"Fco2": [-50, 30]}, ds
        )
        self.assertEqual(merged.variables["Fco2"].flag_check.reject, [8.0, 9.0])
        self.assertEqual(merged.variables["Fco2"].range_check.lower, -50)
        self.assertNotIn("Fco2_QC", merged.variables)

    def test_unreferenced_quality_flag_variable_gets_no_range_default(self):
        # Fh_QC present in L1 but not wired into any site flag_check (e.g. not
        # yet configured) -- not caught by the flag_sources exclusion, so this
        # relies on resolve_default_range itself recognising the QC suffix.
        ds = _resolve_ds(["Fh", "Fh_QC"])
        site_config = L2_config_schema.SiteQCConfig(site_name="Test", variables={})
        merged = L2_config_schema.resolve_qc_config(
            site_config, {}, {"Fh": [-100, 600]}, ds
        )
        self.assertIsNone(merged.variables.get("Fh_QC"))

    def test_site_range_still_overrides_elevation_derived_default(self):
        ds = _resolve_ds(["ps"])
        ds.attrs["elevation"] = 1650.0
        site_config = L2_config_schema.SiteQCConfig(
            site_name="Test",
            variables={
                "ps": L2_config_schema.VariableQCSpec(
                    range_check=L2_config_schema.RangeCheckSpec(lower=60, upper=70)
                ),
            },
        )
        merged = L2_config_schema.resolve_qc_config(
            site_config, {}, {"ps": {"standard_pressure_pm": 10}}, ds
        )
        self.assertEqual(merged.variables["ps"].range_check.lower, 60)

    def test_elevation_derived_default_applies_when_site_is_silent(self):
        ds = _resolve_ds(["ps"])
        ds.attrs["elevation"] = 1650.0
        merged = L2_config_schema.resolve_qc_config(
            L2_config_schema.SiteQCConfig(site_name="Test", variables={}),
            {},
            {"ps": {"standard_pressure_pm": 10}},
            ds,
        )
        self.assertAlmostEqual(
            merged.variables["ps"].range_check.lower, 73.0, delta=0.1
        )

    def test_untouched_variable_omitted_from_result(self):
        ds = _resolve_ds(["SomeRandomVar"])
        site_config = L2_config_schema.SiteQCConfig(site_name="Test", variables={})
        merged = L2_config_schema.resolve_qc_config(site_config, {}, {}, ds)
        self.assertEqual(merged.variables, {})


class CorrectionSchemaTestCase(unittest.TestCase):
    def _spec(self, **fields):
        return L2_config_schema.VariableQCSpec.model_validate(fields)

    def test_open_ended_windows_parse(self):
        spec = self._spec(
            linear=[{"end": "2023-06-01 00:00", "slope": 1.05}],
            wd_offset=[{"start": "2024-01-01 00:00", "offset": -12}],
        )
        self.assertIsNone(spec.linear[0].start)
        self.assertEqual(spec.linear[0].offset, 0.0)
        self.assertIsNone(spec.wd_offset[0].end)

    def test_comments_on_entries_and_variable(self):
        spec = self._spec(
            comment="EddyPro Tau",
            absolute=[{"start": "2023-04-12 16:30", "comment": "signed from here"}],
            exclude_dates=[
                {"start": "2023-01-05", "end": "2023-01-07", "comment": "storm"}
            ],
        )
        self.assertEqual(spec.comment, "EddyPro Tau")
        self.assertEqual(spec.absolute[0].comment, "signed from here")
        self.assertIsNone(spec.absolute[0].end)
        self.assertEqual(spec.exclude_dates[0].comment, "storm")

    def test_exclude_dates_pairs_no_longer_accepted(self):
        with self.assertRaises(ValidationError):
            self._spec(exclude_dates=[["2023-01-05", "2023-01-07"]])

    def test_exclude_dates_start_after_end_rejected(self):
        with self.assertRaises(ValidationError):
            self._spec(exclude_dates=[{"start": "2023-01-07", "end": "2023-01-05"}])

    def test_comment_alone_configures_nothing(self):
        ds = _resolve_ds(["SomeRandomVar"])
        site_config = L2_config_schema.SiteQCConfig(
            site_name="Test", variables={"SomeRandomVar": self._spec(comment="note")}
        )
        merged = L2_config_schema.resolve_qc_config(site_config, {}, {}, ds)
        self.assertEqual(merged.variables, {})

    def test_resolve_keeps_comments(self):
        ds = _resolve_ds(["Fco2"])
        site_config = L2_config_schema.SiteQCConfig(
            site_name="Test",
            variables={
                "Fco2": self._spec(
                    comment="why", absolute=[{"start": "2023-01-01", "comment": "x"}]
                )
            },
        )
        merged = L2_config_schema.resolve_qc_config(site_config, {}, {}, ds)
        self.assertEqual(merged.variables["Fco2"].comment, "why")
        self.assertEqual(merged.variables["Fco2"].absolute[0].comment, "x")

    def test_start_after_end_rejected(self):
        with self.assertRaises(ValidationError):
            self._spec(
                linear=[{"start": "2023-06-01", "end": "2023-01-01", "slope": 2}]
            )

    def test_empty_correction_list_rejected(self):
        with self.assertRaises(ValidationError):
            self._spec(linear=[])

    def test_wd_offset_only_for_wind_direction(self):
        for name in ("Ta_Av", "Wd_SONIC_Sd"):
            cfg = L2_config_schema.SiteQCConfig(
                site_name="TestSite",
                variables={name: self._spec(wd_offset=[{"offset": 10}])},
            )
            with self.assertRaises(ValueError) as ctx:
                L2_config_schema.validate_qc_config_variables(cfg, {name})
            self.assertIn("wd_offset", str(ctx.exception))

        cfg = L2_config_schema.SiteQCConfig(
            site_name="TestSite",
            variables={"Wd_SONIC_Av": self._spec(wd_offset=[{"offset": 10}])},
        )
        L2_config_schema.validate_qc_config_variables(cfg, {"Wd_SONIC_Av"})

    def test_resolve_carries_a_correction_only_entry(self):
        ds = _resolve_ds(["Fco2"])
        site_config = L2_config_schema.SiteQCConfig(
            site_name="Test",
            variables={"Fco2": self._spec(linear=[{"slope": 1.1}])},
        )
        merged = L2_config_schema.resolve_qc_config(site_config, {}, {}, ds)
        self.assertEqual(merged.variables["Fco2"].linear[0].slope, 1.1)


if __name__ == "__main__":
    unittest.main()
