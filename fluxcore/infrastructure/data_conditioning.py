#!/usr/bin/env python3
"""Dataframe conditioning utilities: index validation, aggregation and gap-filling."""

import logging

import pandas as pd

logger = logging.getLogger(__name__)


def check_datetime_index(df: pd.DataFrame) -> None:
    """Raise TypeError if ``df`` does not have a DatetimeIndex.

    Args:
        df: DataFrame to check.

    Raises:
        TypeError: if the index is not a DatetimeIndex.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("DataFrame must have a DatetimeIndex.")


def infer_interval(df: pd.DataFrame) -> int:
    """Infer the time step of a DataFrame in minutes.

    Uses the median of successive index differences, which is robust to
    occasional gaps or duplicate timestamps.

    Args:
        df: DataFrame with a DatetimeIndex.

    Returns:
        Inferred interval in whole minutes.

    Raises:
        TypeError: if the index is not a DatetimeIndex.
        ValueError: if there are fewer than two distinct timestamps, so no
            interval can be inferred.
    """
    check_datetime_index(df)
    median = df.index.to_series().diff().median()
    if pd.isna(median):
        raise ValueError(
            "Cannot infer a time step from fewer than two distinct timestamps"
        )
    return int(median.total_seconds() / 60)


def condition_dataframe(
    df: pd.DataFrame,
    interval_in: int | None = None,
    interval_out: int | None = None,
) -> pd.DataFrame:
    """Condition flux dataframe for merge compatibility.

    Handles:
    - duplicate timestamps
    - off-grid timestamps: records not on the interval grid are dropped
      before the axis is built. Their values were never kept (only grid
      points are), but they used to set the axis's start and end, so a
      corrupt record dated decades away stretched it by years.
    - padded time index (NaN rows inserted for any missing steps)
    - optional resampling to a different output interval

    Args:
        df: DataFrame with a DatetimeIndex.
        interval_in: input interval in minutes. Only used if
            ``interval_out`` is None; inferred from the data if also None.
        interval_out: output interval in minutes. Defaults to
            ``interval_in`` if None.

    Returns:
        Conditioned DataFrame with a complete, uniform time index.

    Raises:
        TypeError: if the index is not a DatetimeIndex.
        ValueError: if neither interval is given and the data has fewer than
            two distinct timestamps.
    """
    check_datetime_index(df)

    df = df.sort_index()
    df = df[df.index.notna()]
    df = df[~df.index.duplicated(keep="first")]

    # Infer only when nothing was supplied: inference needs at least two
    # timestamps, and an incremental tail is routinely a single record (one
    # new 30-min row since the checkpoint), which would otherwise raise and
    # push the caller into a full rebuild.
    interval = interval_out or interval_in or infer_interval(df)
    freq = f"{interval}min"
    on_grid = df.index == df.index.floor(freq)
    if not on_grid.all():
        logger.info(
            "Dropped %d off-grid record(s) (not on the %s grid): %s .. %s",
            int((~on_grid).sum()),
            freq,
            df.index[~on_grid].min(),
            df.index[~on_grid].max(),
        )
        df = df[on_grid]
    return df.resample(freq).asfreq()


AGGREGATION_METHODS = ("mean", "sum", "min", "max", "end", "extreme")


def aggregate_to_interval(
    df: pd.DataFrame,
    interval: int,
    methods: dict[str, str],
    native_interval: int | None = None,
) -> pd.DataFrame:
    """Aggregate a table recorded faster than ``interval`` onto that interval.

    Records are stamped at the END of the period they cover (the logger
    convention), so the value labelled 10:30 is aggregated from the records
    after 10:00 up to and including 10:30.

    Only complete periods are kept. A period's row is dropped unless every
    record it should hold is present, so a partial period at a file's start
    or end (or a logger outage) leaves the period to other files of the
    group or to a gap, rather than to a value from too few records. Within
    a kept row, a column is missing unless all of its records have a value:
    for a sum anything less would undercount, and the same rule is applied
    to every method so there is one. Records off the native grid (e.g. a
    corrupt timestamp) are dropped first so they can't stand in for a
    missing one.

    A table that isn't faster than ``interval`` is returned unchanged.

    Args:
        df: DataFrame with a DatetimeIndex.
        interval: output interval in minutes.
        methods: method for each column, one of ``mean``, ``sum``, ``min``,
            ``max`` or ``end`` (the record at the period's end timestamp,
            for an instantaneous value) or ``extreme`` (the record furthest
            from 0, keeping its sign: for a logger flag, where 0 means no
            issue, a period is flagged if any of its records was). Every
            column must have one.
        native_interval: the table's recording interval in minutes;
            inferred from the data if None.

    Returns:
        DataFrame on the ``interval`` grid, holding only complete periods.

    Raises:
        TypeError: if the index is not a DatetimeIndex.
        ValueError: if a column has no method or an unknown one, or if
            ``interval`` isn't a whole multiple of the native interval.
    """
    check_datetime_index(df)
    missing = [c for c in df.columns if c not in methods]
    if missing:
        raise ValueError(f"No aggregation method for column(s): {missing}")
    unknown = {c: m for c, m in methods.items() if m not in AGGREGATION_METHODS}
    if unknown:
        raise ValueError(
            f"Unknown aggregation method(s) {unknown}; use one of {AGGREGATION_METHODS}"
        )

    df = df.sort_index()
    df = df[df.index.notna()]
    df = df[~df.index.duplicated(keep="first")]
    if native_interval is None:
        native_interval = infer_interval(df)
    if native_interval <= 0 or native_interval >= interval:
        return df
    if interval % native_interval:
        raise ValueError(
            f"Cannot aggregate a {native_interval}-minute table to {interval} "
            "minutes: not a whole multiple"
        )
    df = df[df.index == df.index.floor(f"{native_interval}min")]

    per_period = interval // native_interval
    bins = df.resample(f"{interval}min", closed="right", label="right")
    counts = bins.count()
    n_records = bins.size()

    out = pd.DataFrame(index=counts.index, columns=df.columns, dtype="float64")
    for column in df.columns:
        method = methods[column]
        if method == "end":
            values = df[column].reindex(counts.index)
        elif method == "extreme":
            low, high = bins[column].min(), bins[column].max()
            values = high.where(high.abs() >= low.abs(), low)
        else:
            values = getattr(bins[column], method)()
        out[column] = values.where(counts[column] == per_period)

    out = out[n_records == per_period]
    out.index.name = df.index.name
    return out
