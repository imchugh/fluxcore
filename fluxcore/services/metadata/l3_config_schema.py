#!/usr/bin/env python3
"""Pydantic schema, loading and resolution for per-site L3 configs (DRAFT).

L3 is a lightweight backstop in the PyFluxPro mould. It calculates fluxes
from the L2 covariances where those exist. Each final flux is then picked
from the calculated or the ingested series by `flux_preference`, and the other
series fills the gaps. An ingested flux listed in `drop_ingested` is never
used, not even to fill gaps (e.g. a logger flux without the WPL correction).
L3 also merges and averages the met series, and builds Fg, Ts and Sws from the
site's soil arrays, correcting Fg for heat storage.

Soil arrays have no default. Each names one heat flux plate and the Ts and Sws
sensors that go with it (each an ordered list: the first reporting sensor
wins, so another array's sensor can stand in for a missing or failed one).
Each plate is corrected for storage with its own depth and sensors, and Fg is
the mean of the arrays reporting; Ts and Sws are the means of the arrays'
sensors. An array whose Ts or Sws list has no sensor reporting drops out of
the mean for that record, which is flagged: an uncorrected plate never enters
Fg. A site with no soil_arrays gets no L3 Fg, Ts or Sws.

The site file holds processing choices only, as deltas over
configs/l3/_l3_defaults.yml. Site and installation facts are not configured
here: they are set at L1 from the network's metadata and read from the L2
store's attrs. Where a fact is absent, a network default stands in and the
resolved config records that:

- global attrs: `canopy_height` (for zmd), `soil_bulk_density` (kg/m^3) and
  `soil_organic_content` (mass fraction);
- the flux variables' `height` attr (for zmd);
- the IRGA periods of the CO2 covariance's instrument history, each of which
  may carry `north_separation` / `east_separation` (m, IRGA relative to the
  sonic, EddyPro convention).

Instrument-model constants (path dimensions, integrated head, closed path)
are reference data in the defaults file, looked up by instrument name.
`geometry_policy` decides what happens when Massman geometry would come from
a default: allow (silently, recorded), flag (warn, recorded) or forbid (raise).
"""

import logging
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import xarray as xr
from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from fluxcore.domain.constants import CONFIG_PATH
from fluxcore.infrastructure.file_io import read_yml
from fluxcore.services.metadata.variable_name_parser import (
    VariableNameParseError,
    parse_variable_name,
)

logger = logging.getLogger(__name__)

L3_DEFAULTS_DIR = CONFIG_PATH / "l3"

# Final fluxes: chosen by flux_preference, never configured as a series.
FLUX_QUANTITIES = ("Fco2", "Fe", "Fh", "Fm", "ustar")
SOIL_QUANTITIES = ("Ts", "Sws", "Fg")
# Series L3 calculates itself, keyed to the L2 variable each needs.
L3_CALCULATED = {"Ta_SONIC_Av": "Tv_SONIC_Av"}
# L2 variables the flux calculation needs (2D rotation, Massman, WPL).
FLUX_CALCULATION_INPUTS = (
    "Ux_SONIC_Av", "Uy_SONIC_Av", "Uz_SONIC_Av",
    "Ux_SONIC_Sd", "Uy_SONIC_Sd", "Uz_SONIC_Sd",
    "UxUy", "UxUz", "UyUz",
    "UxT", "UyT", "UzT",
    "UxA", "UyA", "UzA",
    "UxC", "UyC", "UzC",
    "Tv_SONIC_Av", "ps",
)  # fmt: skip
# Store attrs L3 reads site facts from.
SOIL_ATTRS = {
    "bulk_density": "soil_bulk_density",
    "organic_content": "soil_organic_content",
}
SEPARATION_KEYS = ("north_separation", "east_separation")


class FluxPreference(StrEnum):
    """Which flux wins where both a calculated and an ingested one exist."""

    CALCULATED = "calculated"
    INGESTED = "ingested"


class GeometryPolicy(StrEnum):
    """What to do when Massman geometry would come from network defaults."""

    ALLOW = "allow"
    FLAG = "flag"
    FORBID = "forbid"


class Provenance(StrEnum):
    """Where a resolved L3 fact came from."""

    METADATA = "metadata"  # the store's attrs (set at L1 from network metadata)
    INSTRUMENT = "instrument"  # implied by the instrument (integrated head)
    DERIVED = "derived"  # calculated from other facts (zmd from heights)
    DEFAULT = "default"  # network default: the fact is unknown


# --------------------------------------------------------------------------
# Site file schema
# --------------------------------------------------------------------------


class SeriesSpec(BaseModel):
    """One L3 series, built by merge or by average (exactly one of the two).

    merge: the first available source wins. average: the mean of whatever
    sources are available.
    """

    model_config = ConfigDict(extra="forbid")

    merge: list[str] | None = None
    average: list[str] | None = None
    comment: str | None = None

    @model_validator(mode="after")
    def check_one_method(self):
        """Require exactly one non-empty source list."""
        given = [m for m in ("merge", "average") if getattr(self, m) is not None]
        if len(given) != 1:
            raise ValueError("a series needs exactly one of merge or average")
        if not self.sources:
            raise ValueError(f"{given[0]} must list at least one source")
        return self

    @property
    def method(self) -> str:
        """'merge' or 'average'."""
        return "merge" if self.merge is not None else "average"

    @property
    def sources(self) -> list[str]:
        """The source variable names, in order."""
        return self.merge if self.merge is not None else self.average


class SoilArray(BaseModel):
    """One soil microsite: a heat flux plate and the sensors that go with it.

    Ts and Sws are fallback lists: the first sensor reporting wins.
    """

    model_config = ConfigDict(extra="forbid")

    Fg: str
    Ts: list[str]
    Sws: list[str]
    comment: str | None = None

    @model_validator(mode="after")
    def check_quantities(self):
        """Each member must be a plain variable of its slot's quantity."""
        for q in SOIL_QUANTITIES:
            names = getattr(self, q)
            names = [names] if isinstance(names, str) else names
            if not names:
                raise ValueError(f"{q} must list at least one sensor")
            for name in names:
                try:
                    p = parse_variable_name(name)
                except VariableNameParseError as e:
                    raise ValueError(f"{q}: {name!r} is not a variable name") from e
                if p.quantity != q or p.qualifier or p.variable_type_id:
                    raise ValueError(f"{q}: {name!r} is not a {q} sensor")
        return self

    @property
    def sources(self) -> list[str]:
        """Every variable the array uses."""
        return [self.Fg, *self.Ts, *self.Sws]


class L3ConfigSchema(BaseModel):
    """A site's L3 config file: processing choices over the shared defaults."""

    model_config = ConfigDict(extra="forbid")

    site: str
    flux_preference: FluxPreference | None = None
    # Ingested (logger) fluxes L3 never uses, as preferred or as gap fill.
    drop_ingested: list[str] = []
    correct_fg_for_storage: bool = True
    soil_arrays: dict[str, SoilArray] = {}
    series: dict[str, SeriesSpec] = {}

    @field_validator("series", "soil_arrays", mode="before")
    @classmethod
    def none_to_empty(cls, v):
        """A header-only section (`series:` with nothing under it) is empty."""
        return {} if v is None else v

    @field_validator("drop_ingested", mode="before")
    @classmethod
    def none_to_empty_list(cls, v):
        """`drop_ingested:` with nothing under it is empty."""
        return [] if v is None else v

    @field_validator("drop_ingested")
    @classmethod
    def check_drop_ingested(cls, v):
        """Only final fluxes can be dropped."""
        bad = sorted(set(v) - set(FLUX_QUANTITIES))
        if bad:
            raise ValueError(
                f"drop_ingested may only name {list(FLUX_QUANTITIES)}, not {bad}"
            )
        return sorted(set(v), key=FLUX_QUANTITIES.index)

    @field_validator("series")
    @classmethod
    def check_reserved_series(cls, v):
        """Fluxes come from flux_preference and Fg/Ts/Sws from soil_arrays."""
        bad = sorted(set(v) & set(FLUX_QUANTITIES))
        if bad:
            raise ValueError(
                f"series may not define {bad}: final fluxes are chosen by "
                "flux_preference"
            )
        bad = sorted(set(v) & set(SOIL_QUANTITIES))
        if bad:
            raise ValueError(
                f"series may not define {bad}: they are built from soil_arrays"
            )
        return v

    @field_validator("soil_arrays")
    @classmethod
    def check_plates_unique(cls, v):
        """A plate belongs to one array only."""
        plates = [a.Fg for a in v.values()]
        dupes = sorted({p for p in plates if plates.count(p) > 1})
        if dupes:
            raise ValueError(f"plates in more than one soil array: {dupes}")
        return v


def validate_l3_config_structure(file: Path | str) -> L3ConfigSchema:
    """Validate a site L3 config file's YAML structure and return the schema."""
    data = read_yml(file_path=file, enforce_unique_keys=True) or {}
    return L3ConfigSchema(**data)


def load_l3_config(site_name: str, config_dir: Path | str) -> L3ConfigSchema:
    """Load a site's L3 config, or an empty (all-defaults) one if none exists."""
    file_path = Path(config_dir) / f"{site_name}.yml"
    if not file_path.exists():
        return L3ConfigSchema(site=site_name)
    schema = validate_l3_config_structure(file_path)
    if schema.site != site_name:
        raise ValueError(
            f"L3 config {file_path} declares site '{schema.site}', "
            f"expected '{site_name}'"
        )
    return schema


def load_l3_defaults(config_dir: Path | None = None) -> dict:
    """Load the shared L3 defaults (configs/l3/_l3_defaults.yml)."""
    file_path = Path(config_dir or L3_DEFAULTS_DIR) / "_l3_defaults.yml"
    return read_yml(file_path=file_path, enforce_unique_keys=True) or {}


# --------------------------------------------------------------------------
# Resolved contract object
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class IrgaPeriod:
    """One IRGA deployment and the flux-calculation facts that go with it.

    Separations are in PyFluxPro's EddyPro-convention form:
    lateral = |(north, east)|, longitudinal = 0. start/end are as in the
    instrument history (ISO strings, None open-ended).
    """

    instrument: str
    start: str | None
    end: str | None
    apply_wpl: bool
    lateral_separation: float
    longitudinal_separation: float
    separation_source: Provenance


@dataclass(frozen=True)
class SoilProperties:
    """Resolved soil properties for the Fg heat-storage correction."""

    bulk_density: float
    organic_content: float
    source: Provenance


@dataclass(frozen=True)
class SiteL3Config:
    """Assembled L3 config for one site."""

    site_name: str
    flux_preference: FluxPreference
    # Ingested fluxes never used (see L3ConfigSchema.drop_ingested).
    drop_ingested: tuple[str, ...]
    calculate_fluxes: bool
    # Massman zmd and its source; None when no fluxes are calculated.
    zmd: float | None
    zmd_source: Provenance | None
    # One entry per IRGA period; empty when no fluxes are calculated.
    irga_periods: list[IrgaPeriod]
    correct_fg_for_storage: bool
    soil: SoilProperties
    # The site's soil microsites; empty: no L3 Fg, Ts or Sws.
    soil_arrays: dict[str, SoilArray]
    series: dict[str, SeriesSpec]

    @property
    def defaulted(self) -> list[str]:
        """Facts that fell back to network defaults (for flagging/reports)."""
        out = []
        if self.zmd_source == Provenance.DEFAULT:
            out.append("zmd")
        out += [
            f"separation ({p.instrument}, {p.start or '...'} to {p.end or '...'})"
            for p in self.irga_periods
            if p.separation_source == Provenance.DEFAULT
        ]
        if (
            self.correct_fg_for_storage
            and self.soil_arrays
            and self.soil.source == Provenance.DEFAULT
        ):
            out.append("soil")
        return out


# --------------------------------------------------------------------------
# Resolution
# --------------------------------------------------------------------------


def _parsed(names: Iterable[str]) -> dict:
    """Parse the plain data variables (no flags, no unparseable names)."""
    out = {}
    for name in names:
        try:
            p = parse_variable_name(name)
        except VariableNameParseError:
            continue
        if p.variable_type_id is None:
            out[name] = p
    return out


def default_series(
    heights: Mapping[str, float | None],
    flux_height: float | None,
    merge_order: Mapping[str, list[str]],
) -> dict[str, SeriesSpec]:
    """Derive the default L3 series from the available variables.

    Met and radiation, merged in merge_order's class order. Soil has no
    default: Fg, Ts and Sws come from the site's soil_arrays. A series that
    would merely copy a same-named variable is left out.
    """
    parsed = _parsed(heights)
    series: dict[str, SeriesSpec] = {}

    def slow_key(name):
        h = heights.get(name)
        p = parsed[name]
        dist = (
            abs(h - flux_height)
            if h is not None and flux_height is not None
            else math.inf
        )
        return (dist, bool(p.horizontal_location or p.replicate), name)

    for q, order in merge_order.items():
        sources: list[str] = []
        for cls in order:
            if cls == "slow":
                slow = [
                    n
                    for n, p in parsed.items()
                    if p.quantity == q
                    and p.qualifier is None
                    and p.statistic_id in (None, "Av")
                ]
                sources += sorted(slow, key=slow_key)
            else:
                name = f"{q}_{cls}_Av"
                if name in heights or L3_CALCULATED.get(name) in heights:
                    sources.append(name)
        if sources and sources != [q]:
            series[q] = SeriesSpec(merge=sources)

    # Drop identity copies (a one-source series named after its source).
    return {k: s for k, s in series.items() if s.sources != [k]}


def _flux_height(heights: Mapping[str, float | None]) -> float | None:
    for name in ("Fco2", "UxC", "Ux_SONIC_Av", "Fh"):
        if heights.get(name) is not None:
            return heights[name]
    return None


def _resolve_zmd(
    flux_height: float | None, canopy_height: float | None, defaults: dict
) -> tuple[float, Provenance]:
    if flux_height is None:
        raise ValueError("cannot resolve Massman zmd: no flux measurement height")
    if canopy_height is None:  # assume no displacement
        return flux_height, Provenance.DEFAULT
    if canopy_height >= flux_height:
        logger.warning(
            f"canopy height ({canopy_height} m) is not below the flux "
            f"measurement height ({flux_height} m): check the site metadata"
        )
    zmd = flux_height - defaults["displacement_fraction"] * canopy_height
    return round(zmd, 6), Provenance.DERIVED


def _resolve_irga_period(period: Mapping, defaults: dict) -> IrgaPeriod:
    geometry = defaults["instrument_geometry"]
    instrument = period["instrument"]
    if all(period.get(k) is not None for k in SEPARATION_KEYS):
        north, east = (float(period[k]) for k in SEPARATION_KEYS)
        source = Provenance.METADATA
    elif instrument in geometry.get("integrated", []):
        north = east = 0.0
        source = Provenance.INSTRUMENT
    else:
        north, east = (defaults["default_separation"][k] for k in SEPARATION_KEYS)
        source = Provenance.DEFAULT
    return IrgaPeriod(
        instrument=instrument,
        start=period.get("start"),
        end=period.get("end"),
        apply_wpl=instrument not in geometry.get("closed_path", []),
        lateral_separation=math.hypot(north, east),
        longitudinal_separation=0.0,
        separation_source=source,
    )


def _resolve_soil(attrs: Mapping, defaults: dict) -> SoilProperties:
    values = {k: attrs.get(attr) for k, attr in SOIL_ATTRS.items()}
    if all(v is not None for v in values.values()):
        return SoilProperties(
            bulk_density=float(values["bulk_density"]),
            organic_content=float(values["organic_content"]),
            source=Provenance.METADATA,
        )
    # Partly or wholly unknown: both from defaults, so the pair stays consistent.
    return SoilProperties(**defaults["default_soil"], source=Provenance.DEFAULT)


def _warn_unpaired_plates(
    site: str, heights: Mapping[str, float | None], arrays: Mapping[str, SoilArray]
) -> None:
    plates = sorted(
        n
        for n, p in _parsed(heights).items()
        if p.quantity == "Fg" and p.qualifier is None and p.statistic_id is None
    )
    if plates and not arrays:
        logger.warning(f"{site}: no soil_arrays, so L3 makes no Fg, Ts or Sws")
        return
    unpaired = sorted(set(plates) - {a.Fg for a in arrays.values()})
    if unpaired:
        logger.warning(f"{site}: plates in no soil array, left out of Fg: {unpaired}")


def resolve_l3_config(
    schema: L3ConfigSchema,
    *,
    heights: Mapping[str, float | None],
    attrs: Mapping,
    irga_history: Iterable[Mapping] = (),
    geometry_policy: GeometryPolicy = GeometryPolicy.ALLOW,
    defaults: dict | None = None,
) -> SiteL3Config:
    """Merge a site's L3 choices over the shared defaults and the store's facts.

    Args:
        schema: the site's L3 config (load_l3_config).
        heights: every L2 data variable name -> its `height` attr (or None).
        attrs: the store's global attrs (flux_system, canopy_height,
            soil_bulk_density, soil_organic_content).
        irga_history: the IRGA's instrument-history periods (attr form:
            instrument, start, end, optional north/east_separation).
        geometry_policy: allow / flag / forbid default Massman geometry.
        defaults: the shared defaults (load_l3_defaults()), for tests.
    """
    defaults = defaults if defaults is not None else load_l3_defaults()
    site = schema.site
    flux_system = attrs.get("flux_system")

    if schema.flux_preference is not None:
        preference = schema.flux_preference
    elif flux_system in defaults["flux_preference"]:
        preference = FluxPreference(defaults["flux_preference"][flux_system])
    else:
        raise ValueError(
            f"{site}: no default flux_preference for flux_system "
            f"{flux_system!r}; set flux_preference in the site's L3 config"
        )

    calculate = all(v in heights for v in FLUX_CALCULATION_INPUTS)
    zmd = zmd_source = None
    irga_periods: list[IrgaPeriod] = []
    if calculate:
        periods = list(irga_history)
        if not periods:
            raise ValueError(f"{site}: no IRGA instrument history to calculate with")
        unknown = sorted(
            {p["instrument"] for p in periods}
            - set(defaults["instrument_geometry"]["irga"])
        )
        if unknown:
            raise ValueError(
                f"{site}: no L3 instrument geometry for IRGA(s) {unknown}; "
                "add them to _l3_defaults.yml instrument_geometry"
            )
        zmd, zmd_source = _resolve_zmd(
            _flux_height(heights), attrs.get("canopy_height"), defaults
        )
        irga_periods = [_resolve_irga_period(p, defaults) for p in periods]

    soil = _resolve_soil(attrs, defaults)

    series = default_series(heights, _flux_height(heights), defaults["merge_order"])
    known = set(heights) | {k for k, src in L3_CALCULATED.items() if src in heights}
    unknown_sources = {
        f"{target}: {src}"
        for target, spec in schema.series.items()
        for src in spec.sources
        if src not in known
    }
    if unknown_sources:
        raise ValueError(
            f"{site}: L3 series sources not in the L2 store: {sorted(unknown_sources)}"
        )
    series.update(schema.series)

    unknown_soil = {
        f"{key}: {src}"
        for key, array in schema.soil_arrays.items()
        for src in array.sources
        if src not in heights
    }
    if unknown_soil:
        raise ValueError(
            f"{site}: soil array sensors not in the L2 store: {sorted(unknown_soil)}"
        )
    _warn_unpaired_plates(site, heights, schema.soil_arrays)

    config = SiteL3Config(
        site_name=site,
        flux_preference=preference,
        drop_ingested=tuple(schema.drop_ingested),
        calculate_fluxes=calculate,
        zmd=zmd,
        zmd_source=zmd_source,
        irga_periods=irga_periods,
        correct_fg_for_storage=schema.correct_fg_for_storage,
        soil=soil,
        soil_arrays=dict(schema.soil_arrays),
        series=series,
    )

    geometry_defaulted = [d for d in config.defaulted if d != "soil"]
    if geometry_defaulted:
        msg = f"{site}: Massman {'; '.join(geometry_defaulted)} from network defaults"
        if geometry_policy == GeometryPolicy.FORBID:
            raise ValueError(f"{msg}, which geometry_policy=forbid disallows")
        if geometry_policy == GeometryPolicy.FLAG:
            logger.warning(msg)
    return config


def irga_history_from_dataset(ds: xr.Dataset) -> list[dict]:
    """The IRGA periods of the store's CO2 covariance (or flux) history.

    A single-instrument history (role None, e.g. an IRGASON) is its own IRGA.
    """
    for name in ("UxC", "Fco2"):
        if name not in ds:
            continue
        for role in ds[name].attrs.get("instrument_history") or []:
            if role.get("role") in ("irga", None):
                return list(role.get("periods", []))
    return []


def resolve_l3_config_from_dataset(
    schema: L3ConfigSchema, ds: xr.Dataset, **kwargs
) -> SiteL3Config:
    """resolve_l3_config with the store's facts read from an L2 Dataset."""
    heights = {
        v: ds[v].attrs.get("height")
        for v in ds.data_vars
        if not v.endswith("_QCFlag") and v != "crs"
    }
    return resolve_l3_config(
        schema,
        heights=heights,
        attrs=ds.attrs,
        irga_history=irga_history_from_dataset(ds),
        **kwargs,
    )
