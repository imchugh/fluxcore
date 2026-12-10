#!/usr/bin/env python3
"""Derive quantities that aren't directly measured.

derive_missing_humidity: for each (instrument, height) group with Ta and
exactly one of {RH, AH}, derives the missing variable from the other plus Ta
(no pressure needed: it cancels out of the conversion).

derive_co2_mole_fraction: for each CO2c column (Av and Sd only), derives the
corresponding CO2 mole fraction in moist air (not dry: no humidity correction) if
not already present. Ta_Av and ps_Av are used as period-representative inputs for
both Av and Sd derivations.

add_net_radiation: unlike the two above, always (over)writes Fn from
Fsd - Fsu + Fld - Flu rather than filling a gap: a logger-computed Fn is
either redundant with this sum or from a disagreeing secondary instrument
(see calculations.calculate_net_radiation).

add_day_night_indicator: adds a day_night (1/0) indicator variable derived
purely from ds's own time/latitude/longitude/elevation attrs — independent of
any measured variable (deliberately: using a QC-dependent variable like Fsd as
the day/night determinant would be circular for a day/night-aware QC check on
that same variable).

Public API
----------
derive_missing_humidity(result)  -> DatasetBuildIntermediate
derive_co2_mole_fraction(result) -> DatasetBuildIntermediate
add_net_radiation(result)        -> DatasetBuildIntermediate
add_day_night_indicator(ds)      -> xr.Dataset
"""

import copy
import logging
from dataclasses import dataclass

import pandas as pd
import xarray as xr

from fluxcore.domain.enums import StatisticType
from fluxcore.infrastructure import datetime_utils
from fluxcore.services.data.calculations import get_calculation
from fluxcore.services.metadata.canonical_quantity_registry import (
    build_canonical_quantity_registry,
)
from fluxcore.services.metadata.instrument_history import InstrumentHistory

logger = logging.getLogger(__name__)

_HUMIDITY_QUANTITIES = frozenset({"Ta", "RH", "AH"})


@dataclass
class DatasetBuildIntermediate:
    """Staging object carrying the canonical DataFrame and xarray variable metadata."""

    df: pd.DataFrame
    var_attrs: dict[str, dict]


def derive_missing_humidity(
    result: DatasetBuildIntermediate,
) -> DatasetBuildIntermediate:
    """Derive and add the missing humidity variable (RH or AH) for each group.

    A group is an instrument+height combination that has Ta and exactly one
    of {RH, AH}. Returns the result unchanged if there is nothing to derive.
    """
    df = result.df.copy()
    var_attrs = dict(result.var_attrs)

    groups = _group_by_instrument_height(var_attrs)

    for group in groups.values():
        ta_col = group.get("Ta")
        rh_col = group.get("RH")
        ah_col = group.get("AH")

        if ta_col is None:
            continue
        if (rh_col is None) == (ah_col is None):  # both present or both absent
            continue

        if rh_col is not None:
            new_col = _derived_name(rh_col, "RH", "AH")
            df[new_col] = get_calculation("AH")(Ta=df[ta_col], RH=df[rh_col])
            var_attrs[new_col] = _build_attrs(
                source_attrs=var_attrs[rh_col],
                quantity="AH",
                calculated_from=[rh_col, ta_col],
            )
        else:
            new_col = _derived_name(ah_col, "AH", "RH")
            df[new_col] = get_calculation("RH")(AH=df[ah_col], Ta=df[ta_col])
            var_attrs[new_col] = _build_attrs(
                source_attrs=var_attrs[ah_col],
                quantity="RH",
                calculated_from=[ah_col, ta_col],
            )

    return DatasetBuildIntermediate(df=df, var_attrs=var_attrs)


def derive_co2_mole_fraction(
    result: DatasetBuildIntermediate,
) -> DatasetBuildIntermediate:
    """Derive CO2 mole fraction in moist air (umol/mol) from CO2c for all sites.

    Not a dry mole fraction: CO2c is divided by the molar density of moist air
    (calculations.calculate_CO2_mole_fraction), with no humidity correction.

    Processes Av and Sd columns; skips counters and any column where the
    corresponding CO2 column already exists (e.g. CumberlandPlain).
    For each CO2c column, the Ta_Av at the closest height is used; ps_Av is
    taken globally (pressure variation over tower height is negligible).

    Returns the result unchanged if ps is absent or no Ta column can be matched.
    """
    df = result.df.copy()
    var_attrs = dict(result.var_attrs)

    ps_col = _find_quantity_av(df, var_attrs, "ps")
    if ps_col is None:
        return result

    for col, attrs in result.var_attrs.items():
        if attrs.get("quantity") != "CO2c":
            continue
        if attrs.get("statistic_type") not in (StatisticType.AVG, StatisticType.STDEV):
            continue
        new_col = _derived_name(col, "CO2c", "CO2")
        if new_col in df.columns:
            continue
        ta_col = _find_closest_quantity_av(df, var_attrs, "Ta", attrs.get("height"))
        if ta_col is None:
            continue
        df[new_col] = get_calculation("CO2")(CO2c=df[col], Ta=df[ta_col], ps=df[ps_col])
        var_attrs[new_col] = _build_attrs(
            source_attrs=attrs, quantity="CO2", calculated_from=[col, ta_col, ps_col]
        )

    return DatasetBuildIntermediate(df=df, var_attrs=var_attrs)


def add_net_radiation(result: DatasetBuildIntermediate) -> DatasetBuildIntermediate:
    """Always (re)compute Fn from Fsd - Fsu + Fld - Flu; never import a raw Fn.

    Unlike the humidity and CO2 derivations, this does not check whether Fn
    already exists: site configs shouldn't import a raw Fn (see
    calculate_net_radiation for why), and the unconditional write is
    deliberate — this function is the sole source of Fn, not a gap-filler.

    The components are the variables named exactly Fsd, Fsu, Fld and Flu (a
    site's main radiometer), never a second sensor of the same quantity such
    as Fsd_2. Returns result unchanged if any of the four is absent, as a
    safety net rather than raising.
    """
    df = result.df.copy()
    var_attrs = dict(result.var_attrs)

    cols = {}
    for quantity in ("Fsd", "Fsu", "Fld", "Flu"):
        if quantity not in df.columns or quantity not in var_attrs:
            return result
        cols[quantity] = quantity

    df["Fn"] = get_calculation("Fn")(
        Fsd=df[cols["Fsd"]],
        Fsu=df[cols["Fsu"]],
        Fld=df[cols["Fld"]],
        Flu=df[cols["Flu"]],
    )
    var_attrs["Fn"] = _build_attrs(
        source_attrs=var_attrs[cols["Fsd"]],
        quantity="Fn",
        calculated_from=list(cols.values()),
    )

    return DatasetBuildIntermediate(df=df, var_attrs=var_attrs)


def add_day_night_indicator(ds: xr.Dataset) -> xr.Dataset:
    """Add a day_night (1=day, 0=night) indicator, from ds's own attrs and time.

    Purely astronomical (time + lat/lon/elevation via
    fluxcore.infrastructure.datetime_utils.get_day_night_binary) — not derived from any
    measured variable. Not routed through the canonical-quantity/VariableSpec
    machinery (it's not measured, has no instrument/height); added directly,
    same precedent as the 'crs' variable. Returns ds unchanged (with a logged
    warning) if latitude/longitude/elevation aren't all present, rather than
    failing the whole build over one derived convenience variable.

    An empty time axis (an incremental reload with nothing new since the
    checkpoint) gets a zero-length day_night, so the dataset reaches the
    caller's own empty check instead of raising here — which
    incremental_zarr would treat as a failure and answer with a full rebuild.
    """
    lat = ds.attrs.get("latitude")
    lon = ds.attrs.get("longitude")
    elev = ds.attrs.get("elevation")
    if lat is None or lon is None or elev is None:
        logger.warning(
            "Missing latitude/longitude/elevation attrs; skipping day_night indicator"
        )
        return ds

    if ds.sizes["time"] == 0:
        values = pd.Series([], dtype="int64").to_numpy()
    else:
        values = datetime_utils.get_day_night_binary(
            lat=lat, lon=lon, elev=elev, dates=ds.time.values
        ).to_numpy()
    ds["day_night"] = (
        "time",
        values,
        {
            "long_name": "Day/night indicator",
            "units": "1",
            "flag_values": [0, 1],
            "flag_meanings": "night day",
        },
    )
    return ds


def _find_quantity_av(
    df: pd.DataFrame,
    var_attrs: dict[str, dict],
    quantity: str,
) -> str | None:
    """Return the first Av column for the given quantity present in df, or None."""
    for var_name, attrs in var_attrs.items():
        if (
            attrs.get("quantity") == quantity
            and attrs.get("statistic_type") == StatisticType.AVG
            and var_name in df.columns
        ):
            return var_name
    return None


def _find_closest_quantity_av(
    df: pd.DataFrame,
    var_attrs: dict[str, dict],
    quantity: str,
    target_height: float | None,
) -> str | None:
    """Return the Av column for quantity whose height is closest to target_height."""
    best_col = None
    best_dist = float("inf")
    for var_name, attrs in var_attrs.items():
        if (
            attrs.get("quantity") != quantity
            or attrs.get("statistic_type") != StatisticType.AVG
            or var_name not in df.columns
        ):
            continue
        h = attrs.get("height")
        if h is None or target_height is None:
            if best_col is None:  # fall back to first available
                best_col = var_name
            continue
        dist = abs(h - target_height)
        if dist < best_dist:
            best_dist = dist
            best_col = var_name
    return best_col


def _group_by_instrument_height(
    var_attrs: dict[str, dict],
) -> dict[tuple, dict[str, str]]:
    """Group humidity-relevant column names by (instrument, height).

    Returns dict keyed by (instrument, height); values are quantity → column name
    for quantities in {Ta, RH, AH}.
    """
    groups: dict[tuple, dict[str, str]] = {}
    for var_name, attrs in var_attrs.items():
        qty = attrs.get("quantity")
        if qty not in _HUMIDITY_QUANTITIES:
            continue
        key = (attrs["instrument"], attrs["height"])
        groups.setdefault(key, {})[qty] = var_name
    return groups


def _derived_name(source_name: str, source_qty: str, new_qty: str) -> str:
    """Replace the quantity prefix of source_name with new_qty."""
    suffix = source_name[len(source_qty) :]  # preserves leading '_'
    return f"{new_qty}{suffix}"


def _build_attrs(source_attrs: dict, quantity: str, calculated_from: list[str]) -> dict:
    """Build attrs for a derived variable, inheriting spatial/instrument context.

    A derived quantity is calculated, not measured, but it still originates
    from its source variable's instrument (e.g. an HMP's Ta and RH give AH),
    so it carries that instrument, its URI and its history, with every
    period of the history marked calculated from `calculated_from`.
    """
    canonical = build_canonical_quantity_registry().get_base_metadata(quantity)
    return {
        "height": source_attrs["height"],
        "height_range": source_attrs["height_range"],
        "instrument": source_attrs["instrument"],
        "instrument_uri": copy.deepcopy(source_attrs.get("instrument_uri")),
        "instrument_history": InstrumentHistory.from_attr(
            source_attrs["instrument_history"]
        )
        .calculated(calculated_from)
        .to_attr(),
        "long_name": canonical.long_name,
        "quantity": quantity,
        "standard_name": canonical.standard_name,
        "statistic_type": source_attrs["statistic_type"],
        "units": canonical.standard_units,
    }
