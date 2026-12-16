#!/usr/bin/env python3
"""L2 site config: Pydantic schema, loading, validation and resolution (QC).

L2 quality-controls each L1 variable on its own: it flags and masks values
(PyFluxPro's flag codes, see domain.flags) by range checks, date exclusions,
the loggers' own QC flags (flag_check), dependencies on other variables, and
a MAD spike filter, and applies corrections (linear, absolute, wind-direction
offset) that are written down here as transparent metadata rather than in
code. L2 never combines sensors or calculates new quantities: that is L3.

A site's file holds deltas over the shared defaults; resolution merges them
field by field into the SiteQCConfig contract object. Unlike L1, the schema
and the assembly share this module: QC config content (canonical variable
names and numeric thresholds) needs no network-specific resolution.

Where a site's own QC config file lives is the caller's concern
(load_qc_config takes the directory explicitly). The shared, site-independent
defaults tables (configs/L2/_range_defaults.yml, _dependency_defaults.yml)
ship with the code: they change with it and apply to every site.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import xarray as xr
from pydantic import BaseModel, ConfigDict, RootModel, field_validator, model_validator

from fluxcore.domain.constants import CONFIG_PATH
from fluxcore.domain.enums import StatisticType, VariableType
from fluxcore.infrastructure.file_io import read_yml
from fluxcore.services.data import L2_qc
from fluxcore.services.data.calculations import standard_pressure_kpa
from fluxcore.services.metadata.variable_name_parser import (
    VariableNameParseError,
    parse_variable_name,
)

L2_DEFAULTS_DIR = CONFIG_PATH / "L2"

# A _dependency_defaults.yml key of the form <quantity>_<location> is a
# location pattern: one entry for every sensor of that quantity, whatever its
# height (see load_dependency_defaults).
LOCATION_PLACEHOLDER = "<location>"
_PATTERN_KEY = re.compile(r"^([A-Za-z0-9]+)_<location>$")


class RangeCheckSpec(BaseModel):
    """Flag values outside [lower, upper]."""

    model_config = ConfigDict(extra="forbid")

    lower: float
    upper: float

    @model_validator(mode="after")
    def check_order(self):
        """Enforce lower < upper."""
        if self.lower >= self.upper:
            raise ValueError(
                f"range_check lower ({self.lower}) must be < upper ({self.upper})"
            )
        return self


class FlagCheckSpec(BaseModel):
    """Reject values where a logger-supplied quality flag equals a listed value.

    Ported from PyFluxPro's EPQCFlagCheck: the flag variable(s) in `source`
    are only read (never masked); the checked variable is masked wherever any
    source equals any value in `reject`.
    """

    model_config = ConfigDict(extra="forbid")

    source: list[str]
    reject: list[float]

    @field_validator("source", "reject")
    @classmethod
    def check_nonempty(cls, v):
        """Reject an explicitly-empty source or reject list."""
        if len(v) == 0:
            raise ValueError("flag_check source and reject must be non-empty")
        return v


class MADFilterSpec(BaseModel):
    """Median-absolute-deviation despiking, ported from PyFluxPro's do_madfilter."""

    model_config = ConfigDict(extra="forbid")

    reference_var: str
    window_days: int = L2_qc.MAD_WINDOW_DAYS
    fsd_threshold: float = L2_qc.MAD_FSD_THRESHOLD
    zfc: float = L2_qc.MAD_ZFC
    edge_threshold: float | tuple[float, float] = L2_qc.MAD_EDGE_THRESHOLD

    @field_validator("window_days")
    @classmethod
    def check_window_days(cls, v):
        """Enforce a positive window size."""
        if v <= 0:
            raise ValueError("mad_filter.window_days must be > 0")
        return v

    @field_validator("zfc")
    @classmethod
    def check_zfc(cls, v):
        """Enforce a positive z-score scale factor."""
        if v <= 0:
            raise ValueError("mad_filter.zfc must be > 0")
        return v


class _DateWindow(BaseModel):
    """A date range, inclusive; a missing start or end is open-ended.

    `comment` is the reason for the entry (the evidence for a correction or
    exclusion): standalone metadata for people and the UI, never used in
    processing or written to the output, and left out of the config hash.
    """

    model_config = ConfigDict(extra="forbid")

    start: datetime | None = None
    end: datetime | None = None
    comment: str | None = None

    @model_validator(mode="after")
    def check_order(self):
        """Enforce start <= end when both are given."""
        if self.start and self.end and self.start > self.end:
            raise ValueError(f"start ({self.start}) must not be after end ({self.end})")
        return self


class LinearCorrectionSpec(_DateWindow):
    """Rescale values within a date range: slope * value + offset.

    Ported from PyFluxPro's Linear (pfp_ts.ApplyLinear), for an instrument or
    logger program deployed with wrong scaling coefficients. Applied in
    canonical units, before the checks.
    """

    slope: float = 1.0
    offset: float = 0.0


class AbsoluteCorrectionSpec(_DateWindow):
    """Replace values by their absolute value within a date range.

    For a quantity the network reports as a magnitude that a logger or
    processing package started reporting signed (e.g. EddyPro's Tau, which
    became signed at CumberlandPlain in 2023 while |Tau| = rho * u*^2
    throughout). Applied before linear and wd_offset, and before the checks.
    """


class ExcludeDatesSpec(_DateWindow):
    """A date range whose records are flagged bad (exclude_dates)."""


class WdOffsetSpec(_DateWindow):
    """Add an offset to wind direction within a date range, modulo 360.

    Ported from PyFluxPro's Wd offset (pfp_ts.ApplyWdOffset), for a vane or
    sonic installed with a misaligned north. Applied before the checks.
    """

    offset: float


class VariableQCSpec(BaseModel):
    """The corrections and checks configured for one L1 output variable.

    Keyed by the variable's exact store name.
    """

    model_config = ConfigDict(extra="forbid")

    comment: str | None = None  # see _DateWindow.comment
    absolute: list[AbsoluteCorrectionSpec] | None = None
    linear: list[LinearCorrectionSpec] | None = None
    wd_offset: list[WdOffsetSpec] | None = None
    range_check: RangeCheckSpec | None = None
    exclude_dates: list[ExcludeDatesSpec] | None = None
    dependency_check: list[str] | None = None
    flag_check: FlagCheckSpec | None = None
    mad_filter: MADFilterSpec | None = None

    @field_validator(
        "dependency_check", "absolute", "linear", "wd_offset", "exclude_dates"
    )
    @classmethod
    def check_nonempty(cls, v, info):
        """Reject an explicitly-empty list."""
        if v is not None and len(v) == 0:
            raise ValueError(f"{info.field_name} must list at least one entry")
        return v


class QCVariablesSchema(RootModel[dict[str, VariableQCSpec]]):
    """Flat {variable_name: VariableQCSpec} mapping (_dependency_defaults.yml)."""


class L2PathsConfig(BaseModel):
    """Directories for a standalone L2 run (see run_L2).

    Keys match run_L2's arguments, and an argument wins over its key.
    Relative paths resolve against the control file's own directory.
    """

    model_config = ConfigDict(extra="forbid")

    l1_dir: str | None = None
    output_dir: str | None = None


class QCConfigSchema(BaseModel):
    """A site's L2 QC config file: site name, its variables' overrides, paths.

    The same shape as the L1 site config (`site` + `variables`). The file is
    also the L2 control file for a standalone run (run_L2), which may add the
    optional `paths` section; a network adapter never sets it.
    """

    model_config = ConfigDict(extra="forbid")

    site: str
    variables: dict[str, VariableQCSpec] = {}
    paths: L2PathsConfig | None = None

    @field_validator("variables", mode="before")
    @classmethod
    def empty_variables(cls, v):
        """Read a bare `variables:` (no overrides) as an empty mapping."""
        return {} if v is None else v


def validate_qc_config_structure(file: Path | str) -> QCConfigSchema:
    """Validate a site QC config file's YAML structure and return the schema."""
    data = read_yml(file_path=file, enforce_unique_keys=True) or {}
    return QCConfigSchema(**data)


@dataclass(frozen=True)
class SiteQCConfig:
    """Assembled QC config for one site: the checks to apply, per variable."""

    site_name: str
    variables: dict[str, VariableQCSpec]

    @property
    def flag_sources(self) -> set[str]:
        """Logger quality-flag variables named as a flag_check source."""
        return {
            src
            for spec in self.variables.values()
            if spec.flag_check is not None
            for src in spec.flag_check.source
        }

    def dependency_graph_order(self) -> list[str]:
        """Topologically sort configured variables by dependency_check edges.

        Dependencies that aren't themselves configured (no VariableQCSpec) are
        not nodes in this graph — L2_pipeline.apply_qc resolves those directly
        from isnull() rather than from an ordered flag. Raises ValueError on a
        cycle among configured variables.
        """
        edges = {
            name: sorted(set(spec.dependency_check or ()) & set(self.variables))
            for name, spec in self.variables.items()
        }
        order: list[str] = []
        state: dict[str, int] = {}  # 0=unvisited (absent), 1=visiting, 2=done

        def visit(name: str, stack: list[str]) -> None:
            if state.get(name) == 2:
                return
            if state.get(name) == 1:
                cycle = " -> ".join([*stack[stack.index(name) :], name])
                raise ValueError(f"Cyclic dependency_check graph detected: {cycle}")
            state[name] = 1
            for dep in edges[name]:
                visit(dep, [*stack, name])
            state[name] = 2
            order.append(name)

        for name in sorted(self.variables):
            visit(name, [])
        return order


def checkable_variables(ds: xr.Dataset) -> set[str]:
    """Data variables eligible to be QC-checked: excludes flags and crs."""
    return {var for var in ds.data_vars if not var.endswith("_QCFlag") and var != "crs"}


def load_qc_config(site_name: str, config_dir: Path | str) -> SiteQCConfig:
    """Load a site's QC config, or an empty (pass-through) one if none exists.

    Args:
        site_name: the site's name.
        config_dir: directory containing {site_name}.yml.
    """
    file_path = Path(config_dir) / f"{site_name}.yml"

    if not file_path.exists():
        return SiteQCConfig(site_name=site_name, variables={})

    schema = validate_qc_config_structure(file_path)
    if schema.site != site_name:
        raise ValueError(
            f"QC config {file_path} declares site '{schema.site}', "
            f"expected '{site_name}'"
        )
    return SiteQCConfig(site_name=site_name, variables=dict(schema.variables))


def load_range_defaults(config_dir: Path | None = None) -> dict:
    """Load the shared range_check defaults table (configs/L2/_range_defaults.yml).

    No structural validation beyond plain YAML parsing -- this file is
    maintained in-repo, not per-site, so it doesn't need the same
    unknown-key/type strictness as a site's own QC config. Each entry is
    either a [min, max] pair, or a dict keyed by qualifier (Diag only) or
    StatisticType suffix (Av/Sd/Vr/...) -- see the file's own header comment
    for the full keying convention. Returns {} if the file doesn't exist.
    """
    config_dir = config_dir or L2_DEFAULTS_DIR
    file_path = Path(config_dir) / "_range_defaults.yml"

    if not file_path.exists():
        return {}

    return read_yml(file_path=file_path, enforce_unique_keys=True) or {}


def validate_qc_config_variables(
    qc_config: SiteQCConfig, available_variables: Iterable[str]
) -> None:
    """Raise ValueError listing every QC-config variable reference not present.

    Checks top-level variable keys, dependency_check entries, and
    mad_filter.reference_var — anywhere a variable name is referenced. Takes
    available_variables as a plain iterable (no I/O) so the caller can supply
    e.g. an already-open Zarr store's ds.data_vars.
    """
    available = set(available_variables)
    missing = set()

    for name, spec in qc_config.variables.items():
        if spec.wd_offset is not None and not _is_wind_direction(name):
            raise ValueError(
                f"QC config for site {qc_config.site_name!r}: wd_offset is only "
                f"for a wind direction (Wd, not its Sd/Vr), not {name!r}"
            )
        if name not in available:
            missing.add(name)
        for dep in spec.dependency_check or ():
            if dep not in available:
                missing.add(dep)
        if spec.flag_check is not None:
            missing.update(s for s in spec.flag_check.source if s not in available)
        if (
            spec.mad_filter is not None
            and spec.mad_filter.reference_var not in available
        ):
            missing.add(spec.mad_filter.reference_var)

    if missing:
        raise ValueError(
            f"QC config for site {qc_config.site_name!r} references variable(s) "
            f"not present in the data store: {sorted(missing)}"
        )


def _is_wind_direction(name: str) -> bool:
    """True for a wind direction itself; not its spread (Sd/Vr)."""
    try:
        parsed = parse_variable_name(name)
    except VariableNameParseError:
        return False
    return parsed.quantity == "Wd" and parsed.statistic_id not in ("Sd", "Vr")


def load_dependency_defaults(
    config_dir: Path | None = None,
) -> dict[str, VariableQCSpec]:
    """Load configs/L2/_dependency_defaults.yml.

    Network-wide default dependency_check (and, where needed, range_check)
    entries, keyed by exact L1 output variable name or by a location pattern
    <quantity>_<location> (one entry for that quantity's sensors at every
    height: RH_<location> depending on Ta_<location> gives RH_2m a dependency
    on Ta_2m). A pattern entry holds only a dependency_check, every source of
    it a <quantity>_<location> too; an exact entry wins over a pattern.

    Same validation as a site's own QC config's `variables` section
    (QCVariablesSchema) -- unlike _range_defaults.yml's looser
    plain-YAML load, a typo here is caught by Pydantic like a bad site file
    would be. Only some sites actually have the variables these patterns
    target (e.g. raw-covariance/Diag_SONIC/Diag_IRGA sites vs EddyPro-only
    sites) -- resolve_qc_config existence-gates each entry against a site's
    real data at merge time. Returns {} if the file doesn't exist.
    """
    config_dir = config_dir or L2_DEFAULTS_DIR
    file_path = Path(config_dir) / "_dependency_defaults.yml"

    if not file_path.exists():
        return {}

    data = read_yml(file_path=file_path, enforce_unique_keys=True) or {}
    defaults = dict(QCVariablesSchema(data).root)
    for key, spec in defaults.items():
        _validate_default_entry(key, spec)
    return defaults


def _validate_default_entry(key: str, spec: VariableQCSpec) -> None:
    """Check a _dependency_defaults.yml entry's use of the location placeholder.

    A pattern key must be exactly <quantity>_<location>, and its entry may hold
    only a dependency_check (every source naming <location>, so it pairs the
    sensor with its own companions). An exact key may not use the placeholder
    anywhere.
    """
    is_pattern = _PATTERN_KEY.match(key) is not None
    if not is_pattern and ("<" in key or ">" in key):
        raise ValueError(
            f"_dependency_defaults.yml: bad pattern key {key!r}: the only "
            f"placeholder form is <quantity>_{LOCATION_PLACEHOLDER}"
        )
    sources = spec.dependency_check or []
    if not is_pattern:
        if any("<" in src or ">" in src for src in sources):
            raise ValueError(
                f"_dependency_defaults.yml: {key!r} is not a pattern key, so its "
                f"dependency_check may not use {LOCATION_PLACEHOLDER}"
            )
        return
    set_fields = {
        name for name, value in spec.model_dump().items() if value is not None
    }
    if set_fields != {"dependency_check"}:
        raise ValueError(
            f"_dependency_defaults.yml: pattern entry {key!r} may hold only a "
            f"dependency_check, not {sorted(set_fields - {'dependency_check'})}"
        )
    for src in sources:
        if _PATTERN_KEY.match(src) is None:
            raise ValueError(
                f"_dependency_defaults.yml: pattern entry {key!r}: source {src!r} "
                f"must be <quantity>_{LOCATION_PLACEHOLDER}"
            )


def _pattern_dependency(
    var_name: str, dependency_defaults: dict[str, VariableQCSpec]
) -> list[str] | None:
    """The dependency_check a location-pattern default gives var_name, if any.

    A pattern <quantity>_<location> matches a sensor variable named
    <quantity>_<location> and nothing else: a canonical name whose quantity is
    <quantity>, with a vertical location, no instrument qualifier (so
    AH_IRGA_Av never matches AH_<location>) and no statistic or type suffix.
    The sources are the pattern's own, with <location> replaced by the
    variable's location (RH_2m -> Ta_2m). Existence-gating is the caller's.
    """
    try:
        parsed = parse_variable_name(var_name)
    except VariableNameParseError:
        return None
    if (
        parsed.qualifier is not None
        or parsed.vertical_location is None
        or parsed.statistic_id is not None
        or parsed.variable_type_id is not None
    ):
        return None
    key = f"{parsed.quantity}_{LOCATION_PLACEHOLDER}"
    spec = dependency_defaults.get(key)
    if spec is None or not spec.dependency_check:
        return None
    location = var_name[len(parsed.quantity) + 1 :]
    if "_" in location:
        return None
    return [
        src.replace(LOCATION_PLACEHOLDER, location) for src in spec.dependency_check
    ]


def resolve_default_range(
    var_name: str,
    statistic_suffix: str | None,
    range_defaults: dict,
    elevation: float | None = None,
) -> tuple[float, float] | None:
    """Resolve var_name's default [min, max] from range_defaults, or None.

    _range_defaults.yml is the single source of value ranges. quantity and
    qualifier come from parsing var_name itself; statistic_suffix (Av / Sd /
    Vr ..., see StatisticType.suffix) is supplied by the caller from the
    variable's statistic_type -- the authoritative source, not something to
    re-derive from the name, which fails on several real canonical names.
    Lookup order: flat [min, max] for the quantity, then qualifier, then
    statistic suffix. A dict entry with a `standard_pressure_pm` key (station
    pressure, kPa) resolves to standard-atmosphere pressure at `elevation`
    (metres, the L1 store's own ds.attrs["elevation"]) plus/minus that
    half-width, so the bound follows the site rather than needing a
    hand-computed override per site; without an elevation it resolves to None.
    Returns None (no default, pass through) wherever the name doesn't parse,
    the variable is a quality-flag variant of the quantity (e.g. Fco2_QC --
    holds flag codes, not the quantity's physical values, so the quantity's
    own range entry must not apply), the quantity has no entry, or the entry
    is a dict with no matching qualifier or statistic key.

    Public, and Dataset-free, so callers can look up a default range for a
    variable that isn't in a Dataset (lookup_default_range wraps it for one
    that is).
    """
    try:
        parsed = parse_variable_name(var_name)
    except VariableNameParseError:
        return None

    if parsed.variable_type_id == VariableType.QUALITY_FLAG.suffix:
        return None

    entry = range_defaults.get(parsed.quantity)
    if entry is None:
        return None
    if isinstance(entry, list):
        return tuple(entry)

    if "standard_pressure_pm" in entry:
        if elevation is None:
            return None
        centre = standard_pressure_kpa(elevation)
        return (
            centre - entry["standard_pressure_pm"],
            centre + entry["standard_pressure_pm"],
        )

    if parsed.qualifier is not None and parsed.qualifier in entry:
        return tuple(entry[parsed.qualifier])

    if statistic_suffix is not None and statistic_suffix in entry:
        return tuple(entry[statistic_suffix])

    return None


def lookup_default_range(
    ds: xr.Dataset,
    var_name: str,
    range_defaults: dict,
) -> tuple[float, float] | None:
    """resolve_default_range for a variable in ds.

    The statistic is read off the variable's attrs and the elevation off the
    dataset's global attrs.
    """
    statistic_attr = ds[var_name].attrs.get("statistic_type")
    statistic_suffix = (
        StatisticType(statistic_attr).suffix if statistic_attr is not None else None
    )
    elevation = ds.attrs.get("elevation")
    return resolve_default_range(
        var_name,
        statistic_suffix,
        range_defaults,
        elevation=float(elevation) if elevation is not None else None,
    )


def resolve_qc_config(
    qc_config: SiteQCConfig,
    dependency_defaults: dict[str, VariableQCSpec],
    range_defaults: dict,
    ds: xr.Dataset,
) -> SiteQCConfig:
    """Merge network-wide defaults into a site's explicit QC config, field by field.

    For every checkable variable in ds (see checkable_variables), the
    site's own explicit VariableQCSpec field wins if set. Otherwise:
      - range_check falls back to dependency_defaults' own range_check (used
        by quality-flag variables like Diag_SONIC/Fco2_QC that have no
        _range_defaults.yml quantity entry of their own), then to
        lookup_default_range.
      - dependency_check falls back to dependency_defaults' entry for that
        exact variable name, existence-gated against ds: an individual
        source name not present in ds is dropped from the list rather than
        dropping the whole entry; the whole entry is dropped only if every
        source turns out unavailable. With no such entry, an average AH
        falls back to the matching location pattern's entry
        (<quantity>_<location>, see _pattern_dependency), existence-gated the
        same way.

    This is deliberately more tolerant than validate_qc_config_variables
    (strict, applied only to qc_config's own raw entries before this merge
    runs): existence-gating here is what exempts e.g. EddyPro-only sites
    from the SONIC/IRGA defaults with no site-name or instrument-type
    branching anywhere in code -- their conditional variables simply aren't
    in ds, so those defaults silently don't attach.

    A variable with no resolved field from any source (site config or
    defaults) is omitted from the result, same as a variable with no config
    entry at all today.
    """
    available = checkable_variables(ds)
    merged: dict[str, VariableQCSpec] = {}

    # Logger quality-flag variables named as a flag_check source are gate-only
    # inputs: excluded here so they get no checks/no _QCFlag of their own at
    # all, not just no range (resolve_default_range already returns None for
    # any VariableType.QUALITY_FLAG variable) and no default dependency.
    flag_sources = qc_config.flag_sources

    for var_name in available:
        site_spec = qc_config.variables.get(var_name)
        default_spec = dependency_defaults.get(var_name)

        if var_name in flag_sources and site_spec is None:
            continue

        range_check = site_spec.range_check if site_spec else None
        if range_check is None and default_spec is not None:
            range_check = default_spec.range_check
        if range_check is None:
            bounds = lookup_default_range(ds, var_name, range_defaults)
            if bounds is not None:
                range_check = RangeCheckSpec(lower=bounds[0], upper=bounds[1])

        dependency_check = site_spec.dependency_check if site_spec else None
        if (
            dependency_check is None
            and default_spec is not None
            and default_spec.dependency_check
        ):
            gated = [dep for dep in default_spec.dependency_check if dep in available]
            if gated:
                dependency_check = gated
        if dependency_check is None and default_spec is None:
            pattern_sources = _pattern_dependency(var_name, dependency_defaults)
            if pattern_sources:
                gated = [dep for dep in pattern_sources if dep in available]
                if gated:
                    dependency_check = gated

        fields = {
            # Corrections and the remaining checks have no defaults.
            field: getattr(site_spec, field) if site_spec else None
            for field in (
                "comment",
                "absolute",
                "linear",
                "wd_offset",
                "exclude_dates",
                "flag_check",
                "mad_filter",
            )
        }
        fields.update(range_check=range_check, dependency_check=dependency_check)
        # A comment alone configures nothing.
        if all(value is None for key, value in fields.items() if key != "comment"):
            continue

        merged[var_name] = VariableQCSpec(**fields)

    return SiteQCConfig(site_name=qc_config.site_name, variables=merged)
