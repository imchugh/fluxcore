#!/usr/bin/env python3
"""Apply a site's L2 QC config to an xr.Dataset.

The one place that knows about xr.Dataset in the QC path: squeezes the
singleton lat/lon dims L1 carries on every data variable, applies the
configured corrections, runs the checks (services/data/L2_qc.py) in
dependency order, combines their results into a single-cause code, masks
flagged values to NaN, and overwrites each configured variable's {var}_QCFlag.
"""

import numpy as np
import pandas as pd
import xarray as xr

from fluxcore.domain.flags import FLAG_CODES, GOOD_CODES, L2_FLAGS, flag_attrs
from fluxcore.services.data import L2_qc
from fluxcore.services.metadata.L2_config_schema import SiteQCConfig

# Flag codes are domain.flags' L2_FLAGS: PyFluxPro's own (from pfp_ck.py and
# pfp_io.py), so {var}_QCFlag is comparable with real PyFluxPro output for
# benchmarking wherever only one check fires. 0 = OK. The corrections
# (absolute, linear, wd_offset) run first and mark what they changed 10, then
# the checks run in PyFluxPro's execution order (range_check -> flag_check ->
# exclude_dates -> mad_filter, then dependency_check). Unlike PyFluxPro, which
# lets the *last* check to fire overwrite the code, the *first* cause is kept:
# a check only flags records still good (0 or 10), so a missing value stays 1
# and a range-rejected one 2 even when a dependency also fails (decided
# 2026-12-17: otherwise the dependency check, which runs last, relabelled
# hundreds of thousands of missing and rejected records 23). Which records are
# masked is unchanged; only the recorded reason differs from PyFluxPro where
# several checks fire. An OR'd bitmask would keep every cause, but would lose
# the single-code comparability.


def apply_qc(
    ds: xr.Dataset,
    qc_config: SiteQCConfig,
) -> xr.Dataset:
    """Run qc_config's checks over ds, masking flagged values and writing flags.

    Processes configured variables in qc_config.dependency_graph_order() —
    every dependency is fully resolved before anything that depends on it, so
    chained dependency_check references (A depends on B depends on C)
    propagate correctly in a single ordered pass, unlike PyFluxPro's own flat
    two-pass local/dependency split. A dependency that isn't itself a
    configured variable is resolved directly from isnull() rather than an
    ordered flag.

    qc_config must already be fully resolved (site config merged with
    configs/L2/_range_defaults.yml and _dependency_defaults.yml via
    L2_config_schema.resolve_qc_config); apply_qc knows nothing about
    defaults. Defaults therefore take part in dependency resolution like any
    other entry: a default range_check on Diag_SONIC is visible to every
    dependency_check that names it.

    Each configured variable records what ran on it in its attrs (QC_ATTRS):
    the corrections applied and the resolved checks, so the store shows what
    L2 did without the configs or this code.
    """
    ds = ds.copy()
    corrected = _apply_corrections(ds, qc_config)
    for var_name, spec in qc_config.variables.items():
        ds[var_name].attrs.update(_describe_checks(spec))
    resolved_bad: dict[str, pd.Series] = {}

    for var_name in qc_config.dependency_graph_order():
        spec = qc_config.variables[var_name]
        series = _extract_series(ds, var_name)

        code = pd.Series(np.zeros(len(series), dtype=int), index=series.index)
        if var_name in corrected:
            code[corrected[var_name]] = FLAG_CODES["corrected"]
        code[series.isnull()] = FLAG_CODES["missing"]

        if spec.range_check is not None:
            bad = L2_qc.range_check(
                series, spec.range_check.lower, spec.range_check.upper
            )
            _flag_first(code, bad, "range_check")

        if spec.flag_check is not None:
            flag_series = [_extract_series(ds, src) for src in spec.flag_check.source]
            bad = L2_qc.flag_check(flag_series, spec.flag_check.reject)
            _flag_first(code, bad, "flag_check")

        if spec.exclude_dates is not None:
            bad = L2_qc.exclude_dates_check(series.index, spec.exclude_dates)
            _flag_first(code, bad, "exclude_dates")

        if spec.mad_filter is not None:
            reference = _extract_series(ds, spec.mad_filter.reference_var)
            bad = L2_qc.mad_filter(
                series,
                reference,
                time_step_minutes=int(ds.attrs["time_step"]),
                fsd_threshold=spec.mad_filter.fsd_threshold,
                window_days=spec.mad_filter.window_days,
                zfc=spec.mad_filter.zfc,
                edge_threshold=spec.mad_filter.edge_threshold,
            )
            _flag_first(code, bad, "mad_filter")

        if spec.dependency_check is not None:
            dep_flags = [
                resolved_bad[dep]
                if dep in resolved_bad
                else _extract_series(ds, dep).isnull()
                for dep in spec.dependency_check
            ]
            bad = L2_qc.dependency_check(dep_flags)
            _flag_first(code, bad, "dependency_check")

        resolved_bad[var_name] = ~code.isin(GOOD_CODES)
        ds = _write_flag_and_mask(ds, var_name, code)

    # Logger quality-flag sources are gate-only: left unmasked, and L1's own
    # placeholder {src}_QCFlag is dropped rather than left looking like a real
    # L2 flag -- unless the site explicitly configured the flag variable itself.
    for src in sorted(qc_config.flag_sources - set(qc_config.variables)):
        if f"{src}_QCFlag" in ds:
            ds = ds.drop_vars(f"{src}_QCFlag")

    return ds


def _flag_first(code: pd.Series, bad: pd.Series, check: str) -> None:
    """Give check's code to the bad records that no earlier cause has flagged.

    Only records still good (0, or 10 for corrected) take the code, so each
    flag records the first cause that masked the value.
    """
    code[bad & code.isin(GOOD_CODES)] = FLAG_CODES[check]


def _apply_corrections(ds: xr.Dataset, qc_config: SiteQCConfig) -> dict[str, pd.Series]:
    """Apply every configured absolute/linear/wd_offset correction to ds, in place.

    Runs before any check, as PyFluxPro does, so every check (including
    another variable's dependency_check or mad_filter reference) sees
    corrected values. absolute runs first (it fixes how a value was
    reported), then linear (calibration), then wd_offset. Each corrected
    variable records its windows in an absolute_correction /
    linear_correction / wd_offset attribute; entries' comments are config
    metadata only and aren't written out.

    Returns:
        {variable: mask of the records a correction changed}.
    """
    corrected: dict[str, pd.Series] = {}
    for var_name, spec in qc_config.variables.items():
        series = _extract_series(ds, var_name)
        changed = pd.Series(False, index=series.index)
        attrs = {}
        if spec.absolute is not None:
            series, mask = L2_qc.absolute_correction(series, spec.absolute)
            changed |= mask
            attrs["absolute_correction"] = _describe(spec.absolute)
        if spec.linear is not None:
            series, mask = L2_qc.linear_correction(series, spec.linear)
            changed |= mask
            attrs["linear_correction"] = _describe(spec.linear, "slope", "offset")
        if spec.wd_offset is not None:
            series, mask = L2_qc.wd_offset(series, spec.wd_offset)
            changed |= mask
            attrs["wd_offset"] = _describe(spec.wd_offset, "offset")
        if attrs:
            da = ds[var_name]
            ds[var_name] = da.copy(data=series.to_numpy().reshape(da.shape))
            ds[var_name].attrs.update(attrs)
            corrected[var_name] = changed
    return corrected


# The per-variable attrs that record what L2 did: the corrections applied
# (written by _apply_corrections) and the checks run (_describe_checks), each
# named as in the L2 config. L3 drops them from its outputs.
QC_ATTRS = (
    "absolute_correction",
    "linear_correction",
    "wd_offset",
    "range_check",
    "exclude_dates",
    "dependency_check",
    "flag_check",
    "mad_filter",
)


def _describe_checks(spec) -> dict[str, str]:
    """The checks a resolved spec runs, as attrs: the record of what ran.

    The spec is resolved (site config over the defaults, absent sources
    dropped), so these are the checks applied, not the ones configured.
    """
    attrs = {}
    if spec.range_check is not None:
        attrs["range_check"] = f"{spec.range_check.lower},{spec.range_check.upper}"
    if spec.exclude_dates is not None:
        attrs["exclude_dates"] = _describe(spec.exclude_dates)
    if spec.dependency_check is not None:
        attrs["dependency_check"] = ",".join(spec.dependency_check)
    if spec.flag_check is not None:
        attrs["flag_check"] = (
            f"source={','.join(spec.flag_check.source)};"
            f"reject={','.join(str(r) for r in spec.flag_check.reject)}"
        )
    if spec.mad_filter is not None:
        attrs["mad_filter"] = ";".join(
            f"{k}={v}" for k, v in spec.mad_filter.model_dump().items()
        )
    return attrs


def _describe(windows, *fields: str) -> str:
    """Windows as 'start,end,field...;...' (blank start/end: open-ended)."""

    def fmt(dt):
        return "" if dt is None else dt.strftime("%Y-%m-%d %H:%M")

    return ";".join(
        ",".join([fmt(w.start), fmt(w.end), *(str(getattr(w, f)) for f in fields)])
        for w in windows
    )


def _extract_series(ds: xr.Dataset, var_name: str) -> pd.Series:
    """Return var_name's data as a flat, time-indexed pd.Series."""
    da = ds[var_name]
    non_time_dims = [d for d in da.dims if d != "time"]
    if non_time_dims:
        da = da.squeeze(non_time_dims, drop=True)
    series = da.to_pandas()
    series.index = pd.DatetimeIndex(series.index)
    return series


_FLAG_ATTRS = flag_attrs(L2_FLAGS)


def _write_flag_and_mask(ds: xr.Dataset, var_name: str, code: pd.Series) -> xr.Dataset:
    """Overwrite {var_name}_QCFlag and mask var_name to NaN where flagged."""
    da = ds[var_name]
    non_time_dims = [d for d in da.dims if d != "time"]
    reshape = (-1,) + tuple(1 for _ in non_time_dims)

    code_values = code.to_numpy().reshape(reshape)
    ds[f"{var_name}_QCFlag"] = (da.dims, code_values.astype(int))
    ds[f"{var_name}_QCFlag"].attrs.update(
        {
            "long_name": f"{var_name} QC flag",
            "units": "1",
            **_FLAG_ATTRS,
        }
    )

    mask = (~code.isin(GOOD_CODES)).to_numpy().reshape(reshape)
    ds[var_name] = da.where(~xr.DataArray(mask, dims=da.dims, coords=da.coords))

    return ds
