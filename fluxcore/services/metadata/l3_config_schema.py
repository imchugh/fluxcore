#!/usr/bin/env python3
"""Pydantic schema, loading and resolution for per-site L3 configs (DRAFT).

L3 is a lightweight backstop in the PyFluxPro mould. It calculates fluxes
from the L2 covariances where those exist. Each final flux is then picked
from the calculated or the ingested series by `flux_preference`, and the other
series fills the gaps. L3 also merges and averages the met and soil series and
corrects Fg for heat storage.

A site file holds only deltas, like the L2 QC config. Everything else is
derived from configs/l3/_l3_defaults.yml and from the L2 store itself: its
variable names, their `height` attrs, and the `flux_system`, `canopy_height`
and instrument-history attrs.

Massman geometry is resolved with provenance. Each value comes from the site
file, the network's metadata (passed in by the caller, e.g. TERN's site DB),
the instrument (integrated sonic/IRGA heads have zero separation), a
derivation (zmd from heights), or a network default. `geometry_policy` decides
what happens when a default would be used: allow (silently, recorded),
flag (warn, recorded) or forbid (raise).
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
    """Where a resolved L3 setting came from."""

    SITE_CONFIG = "site_config"
    METADATA = "metadata"
    INSTRUMENT = "instrument"
    DERIVED = "derived"
    DEFAULT = "default"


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


class MassmanSpec(BaseModel):
    """Massman correction geometry.

    Every field is optional: what isn't given is resolved from metadata, the
    instrument, heights or defaults.
    """

    model_config = ConfigDict(extra="forbid")

    zmd: float | None = None
    north_separation: float | None = None
    east_separation: float | None = None
    comment: str | None = None

    @model_validator(mode="after")
    def check_values(self):
        """Require zmd > 0 and both separations, non-negative, or neither."""
        if self.zmd is not None and self.zmd <= 0:
            raise ValueError(f"massman.zmd must be > 0, got {self.zmd}")
        if (self.north_separation is None) != (self.east_separation is None):
            raise ValueError("give north_separation and east_separation together")
        for name in ("north_separation", "east_separation"):
            value = getattr(self, name)
            if value is not None and value < 0:
                raise ValueError(f"massman.{name} must be >= 0, got {value}")
        return self

    @property
    def has_separation(self) -> bool:
        """True when the separations are given."""
        return self.north_separation is not None


class SoilSpec(BaseModel):
    """Soil properties for the Fg heat-storage correction."""

    model_config = ConfigDict(extra="forbid")

    bulk_density: float | None = None  # kg/m^3
    organic_content: float | None = None  # mass fraction
    comment: str | None = None

    @field_validator("bulk_density")
    @classmethod
    def check_bulk_density(cls, v):
        """PyFluxPro's clamp range, enforced rather than silently applied."""
        if v is not None and not 100 <= v <= 2500:
            raise ValueError(f"soil.bulk_density must be in [100, 2500], got {v}")
        return v

    @field_validator("organic_content")
    @classmethod
    def check_organic_content(cls, v):
        """A mass fraction."""
        if v is not None and not 0 <= v <= 1:
            raise ValueError(f"soil.organic_content must be in [0, 1], got {v}")
        return v


class L3ConfigSchema(BaseModel):
    """A site's L3 config file: deltas over the shared L3 defaults."""

    model_config = ConfigDict(extra="forbid")

    site: str
    flux_preference: FluxPreference | None = None
    correct_fg_for_storage: bool = True
    massman: MassmanSpec = MassmanSpec()
    soil: SoilSpec = SoilSpec()
    series: dict[str, SeriesSpec] = {}

    @field_validator("massman", "soil", "series", mode="before")
    @classmethod
    def none_to_empty(cls, v):
        """A header-only section (`series:` with nothing under it) is empty."""
        return {} if v is None else v

    @field_validator("series")
    @classmethod
    def check_no_flux_series(cls, v):
        """Final fluxes are chosen by flux_preference, not configured as series."""
        bad = sorted(set(v) & set(FLUX_QUANTITIES))
        if bad:
            raise ValueError(
                f"series may not define {bad}: final fluxes are chosen by "
                "flux_preference"
            )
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
class MassmanGeometry:
    """Resolved Massman inputs for a site.

    Separations are in PyFluxPro's EddyPro-convention form:
    lateral = |(north, east)|, longitudinal = 0.
    """

    zmd: float
    lateral_separation: float
    longitudinal_separation: float
    provenance: dict[str, Provenance]


@dataclass(frozen=True)
class SoilProperties:
    """Resolved soil properties for the Fg heat-storage correction."""

    bulk_density: float
    organic_content: float
    provenance: Provenance


@dataclass(frozen=True)
class SiteL3Config:
    """Assembled L3 config for one site."""

    site_name: str
    flux_preference: FluxPreference
    calculate_fluxes: bool
    massman: MassmanGeometry | None
    # Every IRGA in the site's history -> whether WPL applies to fluxes
    # calculated with it (False for closed-path IRGAs). Empty when no
    # fluxes are calculated.
    apply_wpl: dict[str, bool]
    correct_fg_for_storage: bool
    soil: SoilProperties
    series: dict[str, SeriesSpec]

    @property
    def defaulted(self) -> list[str]:
        """Settings that fell back to network defaults (for flagging/reports)."""
        out = []
        if self.massman is not None:
            out += [
                f"massman.{k}"
                for k, p in self.massman.provenance.items()
                if p == Provenance.DEFAULT
            ]
        if self.correct_fg_for_storage and self.soil.provenance == Provenance.DEFAULT:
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


def _depth(vertical_location: str) -> float:
    """'0.08m' -> 0.08."""
    return float(vertical_location.rstrip("m"))


def default_series(
    heights: Mapping[str, float | None],
    flux_height: float | None,
    merge_order: Mapping[str, list[str]],
) -> dict[str, SeriesSpec]:
    """Derive the default L3 series from the available variables.

    Soil: each depth's sensors are averaged into {Q}_{depth}, and the bare {Q}
    is the shallowest depth's average (or the average of any sensors without
    a depth). Met and radiation: merged in merge_order's class order. A
    series that would merely copy a same-named variable is left out.
    """
    parsed = _parsed(heights)
    series: dict[str, SeriesSpec] = {}

    for q in SOIL_QUANTITIES:
        groups: dict[str | None, list[str]] = {}
        for name, p in parsed.items():
            if p.quantity == q and p.qualifier is None and p.statistic_id is None:
                groups.setdefault(p.vertical_location, []).append(name)
        depths = sorted((d for d in groups if d is not None), key=_depth)
        for d in depths:
            series[f"{q}_{d}"] = SeriesSpec(average=sorted(groups[d]))
        bare = groups.get(None) or (groups[depths[0]] if depths else None)
        if bare:
            series[q] = SeriesSpec(average=sorted(bare))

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


def _resolve_massman(
    site: MassmanSpec,
    metadata: MassmanSpec | None,
    flux_height: float | None,
    canopy_height: float | None,
    irga_instruments: set[str],
    defaults: dict,
) -> MassmanGeometry:
    metadata = metadata or MassmanSpec()
    provenance: dict[str, Provenance] = {}

    if site.zmd is not None:
        zmd, provenance["zmd"] = site.zmd, Provenance.SITE_CONFIG
    elif metadata.zmd is not None:
        zmd, provenance["zmd"] = metadata.zmd, Provenance.METADATA
    elif flux_height is None:
        raise ValueError("cannot resolve Massman zmd: no flux measurement height")
    elif canopy_height is not None:
        if canopy_height >= flux_height:
            logger.warning(
                f"canopy height ({canopy_height} m) is not below the flux "
                f"measurement height ({flux_height} m): check the site metadata"
            )
        zmd = flux_height - defaults["displacement_fraction"] * canopy_height
        provenance["zmd"] = Provenance.DERIVED
    else:  # no canopy height: assume no displacement
        zmd, provenance["zmd"] = flux_height, Provenance.DEFAULT

    integrated = set(defaults["instrument_geometry"].get("integrated", []))
    if site.has_separation:
        north, east = site.north_separation, site.east_separation
        provenance["separation"] = Provenance.SITE_CONFIG
    elif metadata.has_separation:
        north, east = metadata.north_separation, metadata.east_separation
        provenance["separation"] = Provenance.METADATA
    elif irga_instruments and irga_instruments <= integrated:
        north = east = 0.0
        provenance["separation"] = Provenance.INSTRUMENT
    else:
        north = defaults["default_separation"]["north_separation"]
        east = defaults["default_separation"]["east_separation"]
        provenance["separation"] = Provenance.DEFAULT

    return MassmanGeometry(
        zmd=round(zmd, 6),
        lateral_separation=math.hypot(north, east),
        longitudinal_separation=0.0,
        provenance=provenance,
    )


def resolve_l3_config(
    schema: L3ConfigSchema,
    *,
    heights: Mapping[str, float | None],
    flux_system: str | None,
    canopy_height: float | None,
    irga_instruments: Iterable[str] = (),
    metadata_geometry: MassmanSpec | None = None,
    geometry_policy: GeometryPolicy = GeometryPolicy.ALLOW,
    defaults: dict | None = None,
) -> SiteL3Config:
    """Merge a site's L3 deltas over the shared defaults and the store's facts.

    Args:
        schema: the site's L3 config (load_l3_config).
        heights: every L2 data variable name -> its `height` attr (or None).
        flux_system: the store's flux_system attr.
        canopy_height: the store's canopy_height attr (m), if known.
        irga_instruments: every IRGA the site has used (instrument history).
        metadata_geometry: Massman geometry from the network's own metadata,
            ranked below the site file and above everything else.
        geometry_policy: allow / flag / forbid default Massman geometry.
        defaults: the shared defaults (load_l3_defaults()), for tests.
    """
    defaults = defaults if defaults is not None else load_l3_defaults()
    site = schema.site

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
    massman = None
    apply_wpl: dict[str, bool] = {}
    if calculate:
        geometry = defaults["instrument_geometry"]
        unknown_irgas = sorted(set(irga_instruments) - set(geometry["irga"]))
        if unknown_irgas:
            raise ValueError(
                f"{site}: no L3 instrument geometry for IRGA(s) {unknown_irgas}; "
                "add them to _l3_defaults.yml instrument_geometry"
            )
        closed = set(geometry.get("closed_path", []))
        apply_wpl = {irga: irga not in closed for irga in sorted(irga_instruments)}
        massman = _resolve_massman(
            schema.massman,
            metadata_geometry,
            _flux_height(heights),
            canopy_height,
            set(irga_instruments),
            defaults,
        )
        defaulted = [
            k for k, p in massman.provenance.items() if p == Provenance.DEFAULT
        ]
        if defaulted:
            msg = f"{site}: Massman {', '.join(defaulted)} from network defaults"
            if geometry_policy == GeometryPolicy.FORBID:
                raise ValueError(f"{msg}, which geometry_policy=forbid disallows")
            if geometry_policy == GeometryPolicy.FLAG:
                logger.warning(msg)

    soil_defaults = defaults["default_soil"]
    given = (
        schema.soil.bulk_density is not None or schema.soil.organic_content is not None
    )
    soil = SoilProperties(
        bulk_density=schema.soil.bulk_density or soil_defaults["bulk_density"],
        organic_content=(
            schema.soil.organic_content
            if schema.soil.organic_content is not None
            else soil_defaults["organic_content"]
        ),
        provenance=Provenance.SITE_CONFIG if given else Provenance.DEFAULT,
    )

    series = default_series(heights, _flux_height(heights), defaults["merge_order"])
    known = set(heights) | {k for k, src in L3_CALCULATED.items() if src in heights}
    unknown = {
        f"{target}: {src}"
        for target, spec in schema.series.items()
        for src in spec.sources
        if src not in known
    }
    if unknown:
        raise ValueError(
            f"{site}: L3 series sources not in the L2 store: {sorted(unknown)}"
        )
    series.update(schema.series)

    return SiteL3Config(
        site_name=site,
        flux_preference=preference,
        calculate_fluxes=calculate,
        massman=massman,
        apply_wpl=apply_wpl,
        correct_fg_for_storage=schema.correct_fg_for_storage,
        soil=soil,
        series=series,
    )


def irga_instruments_from_dataset(ds: xr.Dataset) -> set[str]:
    """Every IRGA in the instrument history of the store's CO2 covariance/flux.

    A single-instrument history (role None, e.g. an IRGASON) is its own IRGA.
    """
    for name in ("UxC", "Fco2"):
        if name not in ds:
            continue
        for role in ds[name].attrs.get("instrument_history") or []:
            if role.get("role") in ("irga", None):
                return {p["instrument"] for p in role.get("periods", [])}
    return set()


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
        flux_system=ds.attrs.get("flux_system"),
        canopy_height=ds.attrs.get("canopy_height"),
        irga_instruments=irga_instruments_from_dataset(ds),
        **kwargs,
    )
