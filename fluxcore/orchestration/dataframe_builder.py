#!/usr/bin/env python3
"""Build canonical DataFrames from raw instrument file groups.

Public API
----------
build_dataframe_from_context(ctx, quantities, start_date) -> pd.DataFrame
build_dataframe_and_specs(ctx, quantities, start_date)
    -> (pd.DataFrame, dict[str, VariableSpec])
build_dataframe(file_groups, specs_by_alias, n_samples, start_date,
                flux_file, time_step, quantities, valid_from, valid_to)
    -> pd.DataFrame
plausible_record_window(date_commissioned, now) -> (valid_from, valid_to)
"""

import logging
from collections.abc import Callable

import pandas as pd

from fluxcore.domain.enums import DiagnosticType, StatisticType, VariableType
from fluxcore.infrastructure.data_conditioning import (
    aggregate_to_interval,
    condition_dataframe,
    infer_interval,
)
from fluxcore.services.data import raw_data_loader, unit_conversions
from fluxcore.services.data.calculations import get_calculation
from fluxcore.services.metadata.canonical_quantity_registry import (
    resolve_variance_units,
)
from fluxcore.services.metadata.file_group_builder import (
    FileGroup,
    build_file_groups,
)
from fluxcore.services.metadata.site_metadata_builder import SiteContext
from fluxcore.services.metadata.variable_registry import (
    VariableSpec,
    build_variable_registry,
    canonical_output_name,
    group_by_canonical_name,
)

logger = logging.getLogger(__name__)

# A raw record stamped this long before the site's commissioning date, or
# this far in the future, can only come from a wrong logger clock (e.g. a
# clock reset to its epoch after a power loss). The pre-commissioning margin
# keeps installation/test-period records, which commonly predate the recorded
# commissioning date by days to weeks.
PRE_COMMISSIONING_TOLERANCE = pd.Timedelta(days=365)
FUTURE_TOLERANCE = pd.Timedelta(days=1)


def plausible_record_window(
    date_commissioned=None, now: pd.Timestamp | None = None
) -> tuple[pd.Timestamp | None, pd.Timestamp]:
    """(valid_from, valid_to) bounds for raw record timestamps.

    valid_from is ``date_commissioned`` less PRE_COMMISSIONING_TOLERANCE
    (None if the commissioning date is unknown); valid_to is ``now`` (default
    the current time) plus FUTURE_TOLERANCE, which also absorbs any offset
    between the machine's clock and the site's logger time zone.
    """
    if now is None:
        now = pd.Timestamp.now()
    valid_from = (
        pd.Timestamp(date_commissioned) - PRE_COMMISSIONING_TOLERANCE
        if date_commissioned is not None
        else None
    )
    return valid_from, now + FUTURE_TOLERANCE


def _drop_implausible_timestamps(
    df: pd.DataFrame,
    valid_from: pd.Timestamp | None,
    valid_to: pd.Timestamp | None,
    file,
) -> pd.DataFrame:
    """Drop records outside [valid_from, valid_to], logging how many."""
    if df.empty or (valid_from is None and valid_to is None):
        return df
    keep = pd.Series(True, index=df.index)
    if valid_from is not None:
        keep &= df.index >= valid_from
    if valid_to is not None:
        keep &= df.index <= valid_to
    n_dropped = int((~keep).sum())
    if n_dropped:
        dropped = df.index[~keep.to_numpy()]
        logger.warning(
            "Dropped %d record(s) from %s stamped outside the plausible window "
            "%s to %s (%s to %s): wrong logger clock?",
            n_dropped,
            file,
            valid_from,
            valid_to,
            dropped.min(),
            dropped.max(),
        )
        df = df[keep.to_numpy()]
    return df


def build_dataframe_from_context(
    ctx: SiteContext,
    quantities: set[str] | None = None,
    start_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Build a canonical DataFrame from a fully-assembled site context.

    Assembles file_groups and specs_by_alias from the context, then delegates to
    build_dataframe. All site-specific parameters (n_samples, flux_file,
    time_step) are sourced from the context.

    Args:
        ctx: Site runtime config and metadata.
        quantities: Optional set of base quantity names to load (e.g.
            ``{'Fco2', 'Fh'}``). When None, all configured variables are built.
        start_date: If provided, records before this timestamp are discarded.

    Returns:
        Canonical DataFrame with DatetimeIndex.
    """
    df, _ = build_dataframe_and_specs(ctx, quantities=quantities, start_date=start_date)
    return df


def build_dataframe_and_specs(
    ctx: SiteContext,
    quantities: set[str] | None = None,
    start_date: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, dict[str, VariableSpec]]:
    """As build_dataframe_from_context, also returning the alias-keyed specs.

    The specs are the full set built from the context (not filtered by
    `quantities`); dataset_builder derives variable attrs from them.
    """
    runtime_cfg = ctx.runtime_config
    file_groups = build_file_groups(runtime_cfg)
    for group in file_groups.values():
        group.validate_or_raise()
    specs_by_alias = build_variable_registry(
        runtime_cfg=runtime_cfg, file_groups=file_groups
    )
    valid_from, valid_to = plausible_record_window(
        getattr(ctx.metadata, "date_commissioned", None)
    )

    df = build_dataframe(
        file_groups=file_groups,
        specs_by_alias=specs_by_alias,
        quantities=quantities,
        n_samples=ctx.metadata.n_samples,
        start_date=start_date,
        flux_file=runtime_cfg.flux_file,
        time_step=ctx.metadata.time_step,
        valid_from=valid_from,
        valid_to=valid_to,
    )
    return df, specs_by_alias


def build_dataframe(
    file_groups: dict[str, FileGroup],
    specs_by_alias: dict[str, VariableSpec],
    n_samples: int | None = None,
    start_date: pd.Timestamp | None = None,
    flux_file: str | None = None,
    time_step: int | None = None,
    quantities: set[str] | None = None,
    valid_from: pd.Timestamp | None = None,
    valid_to: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Build the canonical dataframe.

    Raw records stamped before ``valid_from`` or after ``valid_to`` are
    dropped as each file is read, with a warning (a wrong logger clock; see
    plausible_record_window, which build_dataframe_and_specs uses to set
    them from the site's commissioning date).

    When ``quantities`` is supplied, the specs_by_alias is filtered to only entries
    where ``spec.quantity in quantities``, and ``file_groups`` is further
    reduced to only those groups referenced by the filtered specs_by_alias.  When
    ``None``, the full specs_by_alias and all file groups are used.

    Step 1 — per file group: load all files, apply aliasing, conversions,
              condition, and concatenate vertically.
    Step 2 — concatenate all file groups horizontally, then convert the raw
              columns whose units need other quantities (e.g. a mixing-ratio
              covariance needs the dry-air density; see
              _apply_auxiliary_conversions).
    Step 3 — merge overlapping instrument periods into single columns.
    Step 4 — rename aliased columns to canonical output names, then fill
              each calculated input's period (calculate_from) from its
              source variables.
    Step 5 — truncate to the flux record's temporal extent (on the regular
              time grid, so a span with no record in any file group is
              missing-value rows, not a jump in the time axis), so that
              ancillary data predating the flux system does not produce empty
              output years. The flux record is ``flux_file`` (the current
              flux file) plus every earlier file stitched into the same
              variables (see _flux_extent_groups), so a logger changeover
              doesn't cut off the older era. With ``start_date`` (an
              incremental tail), the tail instead spans start_date to the last
              new record in ``flux_file`` itself on the regular time grid, and
              is empty if there is no new flux record: exactly the rows a full
              build would add after start_date, so appending it can't run the
              store ahead of the flux data or leave holes in its time axis.
    """
    extent_groups = _flux_extent_groups(specs_by_alias, flux_file)

    helper_columns: set[str] = set()
    if quantities is not None:
        kept = {
            alias: spec
            for alias, spec in specs_by_alias.items()
            if spec.quantity in quantities
        }
        # A kept variable's unit conversion may need other quantities, and
        # a calculated period (its own or theirs) its source variables; they're
        # built for the purpose and dropped afterwards.
        auxiliary = {
            quantity
            for spec in kept.values()
            for quantity in unit_conversions.auxiliary_quantities(spec.site_units)
        }
        needed = {
            alias: spec
            for alias, spec in specs_by_alias.items()
            if alias in kept or spec.quantity in auxiliary
        }
        sources = {
            source
            for spec in needed.values()
            if spec.calculate_from
            for source in spec.calculate_from
        }
        extra = {
            alias: spec
            for alias, spec in specs_by_alias.items()
            if (spec.canonical_name in sources or alias in needed) and alias not in kept
        }
        helper_columns = {canonical_output_name(s) for s in extra.values()} - {
            canonical_output_name(s) for s in kept.values()
        }
        specs_by_alias = {**kept, **extra}
        active_groups = {spec.file_group for spec in specs_by_alias.values()}
        file_groups = {
            name: fg for name, fg in file_groups.items() if name in active_groups
        }

    # Step 1
    empty = pd.DataFrame(index=pd.DatetimeIndex([], name="time"))
    dfs = []
    flux_index = None
    extent_indexes = []
    for group_name, file_group in file_groups.items():
        # A table recorded faster than time_step is aggregated, and the first
        # period after start_date holds records from before it: load from the
        # period's start (the extra record of a time_step table is trimmed).
        load_from = start_date
        if start_date is not None and time_step is not None:
            load_from = start_date - pd.Timedelta(minutes=time_step)
        loader = raw_data_loader.get_data_loader(
            file_group.file_format, start_date=load_from
        )
        group_df = _build_file_group_dataframe(
            file_group=file_group,
            loader=loader,
            specs_by_alias=specs_by_alias,
            n_samples=n_samples,
            start_date=start_date,
            time_step=time_step,
            valid_from=valid_from,
            valid_to=valid_to,
        )
        if not group_df.columns.empty:
            # Only trust flux_index from a group that actually has rows
            # this cycle — an empty (NaN-placeholder) flux group must not
            # set it to an empty index, which would break Step 5 below.
            if group_name == flux_file and not group_df.empty:
                flux_index = group_df.index
            if group_name in extent_groups and not group_df.empty:
                extent_indexes.append(group_df.index)
            dfs.append(group_df)

    # Step 2
    if not dfs:
        # No file group had any rows in the requested window (e.g. a
        # checkpoint-based tail read with no new records since last run) —
        # nothing to concatenate. Return an empty frame with a properly
        # typed time index rather than letting pd.concat raise, so callers
        # can treat "no new data yet" as a normal, empty result.
        return empty
    df = pd.concat(dfs, axis=1)
    df = _apply_auxiliary_conversions(df=df, specs_by_alias=specs_by_alias)

    # Step 3
    df = _merge_overlapping_variables(df=df, specs_by_alias=specs_by_alias)

    # Step 4
    df = _rename_to_canonical(df=df, specs_by_alias=specs_by_alias)
    df = _apply_calculated_inputs(df=df, specs_by_alias=specs_by_alias)
    df = df.drop(columns=list(helper_columns), errors="ignore")

    # Step 5
    if start_date is None:
        # Only when the current flux file contributed rows: a quantities
        # filter that leaves out the flux file (or an empty one) skips the
        # trim, as before, rather than trimming to an older era alone.
        if flux_index is not None:
            start = min(index.min() for index in extent_indexes)
            end = max(index.max() for index in extent_indexes)
            df = df.loc[start:end]
            # Each file group is already on the regular grid, but a span
            # where no group has a record (e.g. between a logger changeover's
            # last old and first new record) would otherwise be a jump in the
            # time axis rather than missing-value rows.
            if time_step is not None:
                df = df.reindex(
                    pd.date_range(
                        start, end, freq=f"{time_step}min", name=df.index.name
                    )
                )
    elif flux_file in file_groups:
        if flux_index is None:
            return empty
        df = df.loc[: flux_index.max()]
        if time_step is not None:
            df = df.reindex(
                pd.date_range(
                    start_date,
                    flux_index.max(),
                    freq=f"{time_step}min",
                    name=df.index.name,
                )
            )

    return df


def _flux_extent_groups(
    specs_by_alias: dict[str, VariableSpec], flux_file: str | None
) -> set[str]:
    """File groups whose records make up the flux record.

    ``flux_file`` itself, plus every group that supplies an earlier (or
    later) era of a variable ``flux_file`` supplies — i.e. the old logger's
    files after a changeover, stitched in through the variables' raw inputs.
    A site that has never changed logger gets just ``{flux_file}``.
    Ancillary groups (soil, profile) that feed only their own variables are
    not included, so they are still trimmed to the flux record.
    """
    if flux_file is None:
        return set()
    flux_variables = {
        spec.canonical_name
        for spec in specs_by_alias.values()
        if spec.file_group == flux_file
    }
    return {flux_file} | {
        spec.file_group
        for spec in specs_by_alias.values()
        if spec.canonical_name in flux_variables and spec.file_group is not None
    }


def _build_file_group_dataframe(
    file_group: FileGroup,
    loader: Callable,
    specs_by_alias: dict[str, VariableSpec],
    n_samples: int | None = None,
    start_date: pd.Timestamp | None = None,
    time_step: int | None = None,
    valid_from: pd.Timestamp | None = None,
    valid_to: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Load and process all files in a file group.

    For each file: load, filter to expected variables, copy each raw column
    to its inputs' aliases, apply statistical transforms and unit
    conversions.  Then concatenate
    vertically across the group's files and condition the time index.
    Files whose latest record predates start_date are skipped entirely.

    A file recorded faster than ``time_step`` (e.g. a 10- or 15-minute soil
    or met table) is aggregated onto it before conversion, each column by its
    statistic (mean, sum, min, max; an instantaneous value takes the record
    at the period's end; a quality flag its record furthest from 0, so a
    period is flagged if any of its records was), keeping complete periods
    only; see
    ``aggregate_to_interval``. A standard deviation, variance or covariance
    can't be combined from shorter periods, so such a variable in a faster
    table raises.

    Overlapping timestamps cascade in `FileGroup.all_files` order: master,
    then backups newest to oldest, then patches. Each file only contributes
    the timestamps no higher-precedence file has; the whole record is taken
    from the winning file (records are not merged column by column).
    """
    # Each input gets its own copy of its raw column: one column can feed
    # several inputs (eras of a column whose units or instrument changed,
    # or two variables), so columns are copied per alias, not renamed.
    aliases_by_raw_name: dict[str, list[str]] = {}
    for entry in specs_by_alias.values():
        if entry.file_group == file_group.group:
            aliases_by_raw_name.setdefault(entry.raw_name, []).append(entry.alias)
    group_aliases = [a for aliases in aliases_by_raw_name.values() for a in aliases]

    dfs = []
    for file in file_group.variables_by_file:
        df = loader(file)
        df = _drop_implausible_timestamps(df, valid_from, valid_to, file)

        if start_date is not None and (df.empty or df.index.max() < start_date):
            continue

        df = _filter_variables(df=df, variables=file_group.expected_variables)

        df = pd.DataFrame(
            {
                alias: df[col]
                for col in df.columns
                for alias in aliases_by_raw_name.get(col, [])
            },
            index=df.index,
        )

        native_interval = _native_interval(df)
        if time_step is not None and native_interval is not None:
            if 0 < native_interval < time_step:
                df = aggregate_to_interval(
                    df,
                    interval=time_step,
                    methods=_aggregation_methods(df.columns, specs_by_alias, file),
                    native_interval=native_interval,
                )
                logger.info(
                    "Aggregated %s from %d- to %d-minute periods",
                    file,
                    native_interval,
                    time_step,
                )

        if start_date is not None:
            df = df[df.index >= start_date]
            if df.empty:
                continue

        df = _apply_conversions(
            df=df, specs_by_alias=specs_by_alias, n_samples=n_samples
        )

        dfs.append(df)

    if not dfs:
        # No file in this group contributed a row in the requested window
        # (e.g. this group's source file simply hasn't been touched since
        # the last incremental checkpoint — a slower-cadence logger, say).
        # Still register the group's expected columns as an empty frame
        # rather than dropping them: pd.concat(axis=1) in build_dataframe
        # then NaN-fills them across whatever time range other groups DID
        # produce, keeping this group's variables in the result at all —
        # a real gap, not a silent omission. This matters most for Zarr's
        # incremental append: without it, a variable that's absent for one
        # tail cycle never gets its store array appended to at all, and
        # falls permanently behind the variables that did have new rows.
        return pd.DataFrame(
            columns=group_aliases,
            index=pd.DatetimeIndex([], name="time"),
            dtype="float64",
        )

    # dfs is in precedence order, so keep="first" keeps the winning file's
    # record; dedupe before sorting because sort_index isn't stable.
    df = pd.concat(dfs)
    df = df[~df.index.duplicated(keep="first")].sort_index()

    # Same rule as the no-files branch above, for a configured variable whose
    # column is absent from every file read this time (e.g. a sensor dropped
    # from the logger program, so only older backup files still carry it): add
    # it as all-NaN. The group's columns must always be its full configured
    # set, independent of which files a given read happened to touch;
    # otherwise an incremental tail's variable set differs from the store's
    # (built from all files) and the append is refused.
    missing = [alias for alias in group_aliases if alias not in df.columns]
    if missing:
        df = df.reindex(columns=[*df.columns, *missing])

    return condition_dataframe(df, interval_out=time_step)


def _native_interval(df: pd.DataFrame) -> int | None:
    """A file's recording interval in minutes, or None if it can't be told."""
    index = df.index[df.index.notna()].unique()
    if len(index) < 2:
        return None
    return infer_interval(pd.DataFrame(index=index.sort_values()))


_AGGREGATION_BY_STATISTIC = {
    StatisticType.AVG: "mean",
    StatisticType.SUM: "sum",
    StatisticType.MIN: "min",
    StatisticType.MAX: "max",
    StatisticType.SAMPLE: "end",
}


def _aggregation_methods(
    columns, specs_by_alias: dict[str, VariableSpec], file
) -> dict[str, str]:
    """Each column's aggregation method, from its raw data's statistic."""
    methods = {}
    for column in columns:
        spec = specs_by_alias[column]
        if spec.variable_type == VariableType.QUALITY_FLAG:
            # Flags have no statistic. 0 means no issue in every scheme the
            # loggers use (EasyFlux 1-9, SmartFlux 0/1/2, -1 calibration
            # markers), so a period takes its worst record.
            methods[column] = "extreme"
            continue
        statistic = spec.raw_statistic_type
        if statistic not in _AGGREGATION_BY_STATISTIC:
            raise ValueError(
                f"{column} in {file} is recorded faster than the site's time "
                f"step, but its statistic ({statistic}) can't be combined from "
                "shorter periods"
            )
        methods[column] = _AGGREGATION_BY_STATISTIC[statistic]
    return methods


def _filter_variables(df: pd.DataFrame, variables: set) -> pd.DataFrame:
    """Keep only columns present in the expected variable set."""
    return df[[c for c in df.columns if c in variables]].copy()


def _apply_conversions(
    df: pd.DataFrame,
    specs_by_alias: dict[str, VariableSpec],
    n_samples: int | None = None,
) -> pd.DataFrame:
    """Apply statistical transforms and unit conversions in a single pass.

    For variance inputs (the input's raw statistic, which may differ from the
    variable's): take the square root (data → stdev), then derive the
    post-transform units and convert further if site stdev-form units differ
    from canonical stdev-form units.

    For counter variables: output is always invalid_count (0 = no error).
    Sites storing valid_count are converted via unit_conversions; sites
    already storing invalid_count pass through unchanged. diag_type on the
    VariableSpec determines which path is taken.

    For all other variables: convert units if site units differ from canonical.

    QC variables (dimensionless on both sides) pass through unchanged.
    """
    for variable in df.columns:
        if variable not in specs_by_alias:
            continue

        spec = specs_by_alias[variable]
        from_units = spec.site_units

        # The raw data's own statistic, not the variable's: a stitched
        # variable can mix variance and standard-deviation inputs.
        if spec.raw_statistic_type == StatisticType.VAR:
            df[variable] = df[variable] ** 0.5
            from_units = resolve_variance_units(spec.site_units)

        if spec.variable_type == VariableType.COUNTER:
            if spec.diag_type == DiagnosticType.VALID_COUNT:
                if n_samples is None:
                    raise ValueError(
                        f"Counter variable {variable!r} has diag_type="
                        f"'valid_count' but n_samples is not available. "
                        f"Ensure site metadata includes time_step and freq_hz."
                    )
                converter = unit_conversions.get_unit_conversion("Diag")
                try:
                    result = converter(
                        data=df[variable],
                        from_units="valid_count",
                        n_samples=n_samples,
                    )
                except Exception as e:
                    raise RuntimeError(
                        f"Diagnostic conversion failed for {variable!r}"
                    ) from e
                df[variable] = result
            # INVALID_COUNT: pass through unchanged
            continue

        if unit_conversions.auxiliary_quantities(from_units):
            continue  # needs other quantities: _apply_auxiliary_conversions

        if from_units != spec.canonical_units:
            converter = unit_conversions.get_unit_conversion(spec.quantity)
            try:
                result = converter(data=df[variable], from_units=from_units)
            except Exception as e:
                raise RuntimeError(
                    f"Unit conversion failed for {variable!r} "
                    f"({from_units!r} → {spec.canonical_units!r})"
                ) from e
            df[variable] = result

    return df


def _apply_auxiliary_conversions(
    df: pd.DataFrame,
    specs_by_alias: dict[str, VariableSpec],
) -> pd.DataFrame:
    """Convert the raw columns whose units need other quantities.

    _apply_conversions leaves these alone (unit_conversions.
    AUXILIARY_QUANTITIES lists them). They're converted here, on the joined
    frame and before stitching, one raw column at a time, so a stitched
    variable's other inputs are untouched. The other quantities come from a
    provisional assembly of the frame (stitched, canonical names, calculated
    inputs filled), so they can come from any file or be calculated. Each
    must be exactly one of the site's variables.
    """
    deferred = {
        alias: spec
        for alias, spec in specs_by_alias.items()
        if alias in df.columns
        and unit_conversions.auxiliary_quantities(spec.site_units)
    }
    if not deferred:
        return df

    assembled = _apply_calculated_inputs(
        df=_rename_to_canonical(
            df=_merge_overlapping_variables(
                df=df.copy(), specs_by_alias=specs_by_alias
            ),
            specs_by_alias=specs_by_alias,
        ),
        specs_by_alias=specs_by_alias,
    )
    for alias, spec in deferred.items():
        auxiliary = {}
        for quantity in unit_conversions.auxiliary_quantities(spec.site_units):
            columns = {
                canonical_output_name(s)
                for s in specs_by_alias.values()
                if s.quantity == quantity
            }
            if len(columns) != 1:
                raise ValueError(
                    f"{spec.canonical_name} is in {spec.site_units!r}, whose "
                    f"conversion needs one {quantity} variable; the site has "
                    f"{sorted(columns) or 'none'}"
                )
            (column,) = columns
            auxiliary[quantity] = (
                assembled[column]
                if column in assembled.columns
                else pd.Series(float("nan"), index=df.index)
            )
        converter = unit_conversions.get_unit_conversion(spec.quantity)
        try:
            df[alias] = converter(
                data=df[alias], from_units=spec.site_units, **auxiliary
            )
        except Exception as e:
            raise RuntimeError(
                f"Unit conversion failed for {alias!r} "
                f"({spec.site_units!r} → {spec.canonical_units!r})"
            ) from e
    return df


def _get_merge_blocks(specs_by_alias: dict[str, VariableSpec]) -> dict:
    """Identify canonical variables constructed from multiple raw inputs.

    These are instrument changeovers.

    Returns:
        dict keyed by canonical name; values are alias → {begin, end} dicts.
    """
    rslt = {}

    for canonical_name, var_specs in group_by_canonical_name(specs_by_alias).items():
        if len(var_specs) <= 1:
            continue

        rslt[canonical_name] = {
            spec.alias: {"begin": spec.begin, "end": spec.end} for spec in var_specs
        }

    return rslt


def _merge_overlapping_variables(
    df: pd.DataFrame,
    specs_by_alias: dict[str, VariableSpec],
) -> pd.DataFrame:
    """Merge overlapping instrument periods into single canonical columns."""
    merge_blocks = _get_merge_blocks(specs_by_alias)

    if not merge_blocks:
        return df

    merged = {}
    drop_cols = []

    for canonical_name, block in merge_blocks.items():
        merged[canonical_name] = _merge_block(df=df, block=block)
        drop_cols.extend(block.keys())

    return df.drop(columns=drop_cols, errors="ignore").join(pd.DataFrame(merged))


def _merge_block(
    df: pd.DataFrame,
    block: dict[str, dict],
) -> pd.Series:
    """Assemble one canonical series from consecutive instrument segments."""
    result = pd.Series(index=df.index, dtype=float)

    for alias, info in block.items():
        if alias not in df.columns:
            # Alias's source file contributed no rows in the requested
            # window (e.g. a start_date-restricted tail read past this
            # instrument era) — nothing for this segment to contribute.
            continue
        segment = df.loc[info["begin"] : info["end"], alias]
        result.loc[segment.index] = segment

    return result


def _rename_to_canonical(
    df: pd.DataFrame,
    specs_by_alias: dict[str, VariableSpec],
) -> pd.DataFrame:
    """Rename aliased columns to their canonical output names."""
    rename_map = {
        alias: canonical_output_name(spec)
        for alias, spec in specs_by_alias.items()
        if alias in df.columns
    }

    return df.rename(columns=rename_map)


def _apply_calculated_inputs(
    df: pd.DataFrame,
    specs_by_alias: dict[str, VariableSpec],
) -> pd.DataFrame:
    """Fill each calculated input's period from its source variables.

    Runs on the assembled canonical frame, so the sources are already
    stitched and in canonical units, which is what the registered
    calculation for the variable's quantity takes. The period is the
    input's begin/end (inclusive, open-ended when None); the variable's
    other inputs never overlap it (site_config_schema rejects that). A
    variable with no measured input in this read gets its column here.
    """
    calculated = [s for s in specs_by_alias.values() if s.calculate_from]
    if not calculated or df.empty:
        return df

    output_names = {
        spec.canonical_name: canonical_output_name(spec)
        for spec in specs_by_alias.values()
    }
    quantities = {
        spec.canonical_name: spec.quantity for spec in specs_by_alias.values()
    }

    for spec in calculated:
        target = output_names[spec.canonical_name]
        if target not in df.columns:
            df[target] = float("nan")
        window = df.loc[spec.begin : spec.end]
        if window.empty:
            continue
        source_columns = [output_names.get(source) for source in spec.calculate_from]
        if any(col is None or col not in df.columns for col in source_columns):
            continue  # a source absent from this read: the period stays empty
        calculation = get_calculation(spec.quantity)
        values = calculation(
            **{
                quantities[source]: window[col]
                for source, col in zip(spec.calculate_from, source_columns, strict=True)
            }
        )
        df.loc[window.index, target] = values

    return df
