#!/usr/bin/env python3
"""Load raw TOA5/EddyPro files into time-indexed DataFrames."""

import csv
import logging
import pathlib

import pandas as pd

from fluxcore.domain.constants import DATA_TIME_FORMAT, TIME_INDEX_NAME
from fluxcore.domain.enums import FileFormat
from fluxcore.infrastructure import file_io

logger = logging.getLogger(__name__)

# Each format's file layout, as consumed by file_io.read_csv_data: header line
# positions, separator, non-numeric columns, NA sentinel, and CSV quoting mode.
_LAYOUTS = {
    FileFormat.TOA5: {
        "header_lines": {"info": 0, "variable": 1, "units": 2, "sampling": 3},
        "separator": ",",
        "non_numeric_cols": ["TIMESTAMP"],
        # "NAN": Campbell's float sentinel. "-2147483648" (INT32_MIN): Campbell's
        # NaN convention for LONG (integer) fields -- appears raw in TOA5 files
        # (e.g. Diag_SONIC/Diag_IRGA at some sites), not something our code writes.
        # "INF"/"-INF": Campbell's overflow / divide-by-zero results (seen in
        # EasyFlux TAU at SilverPlains, heat flux plates at MyallValeA/B) --
        # never a valid measurement.
        "na_values": ["NAN", "-2147483648", "INF", "-INF"],
        "quoting": csv.QUOTE_NONNUMERIC,
    },
    FileFormat.EDDYPRO: {
        "header_lines": {"variable": 0, "units": 1},
        "separator": "\t",
        "non_numeric_cols": ["DATAH", "filename", "date", "time"],
        "na_values": "NaN",
        "quoting": csv.QUOTE_MINIMAL,
    },
}


def load_raw_data(
    file_path: pathlib.Path,
    file_format: FileFormat | str,
    **read_csv_kwargs,
) -> pd.DataFrame:
    """Load a raw TOA5/EddyPro file into a time-indexed DataFrame.

    **read_csv_kwargs are forwarded to pd.read_csv (via file_io.read_csv_data)
    — e.g. usecols=[...] to restrict which columns are parsed out of a wide
    file. If usecols is given, it must include the file format's timestamp
    column(s) ('TIMESTAMP' for TOA5; 'date' and 'time' for EddyPro), since
    the date formatter below depends on them.
    """
    file_format = FileFormat(file_format)
    df = file_io.read_csv_data(
        file_path=file_path,
        layout=_LAYOUTS[file_format],
        on_bad_lines="skip",
        **read_csv_kwargs,
    )
    return DATE_FORMATTERS[file_format](df)


# TOA5 timestamps carry fractional seconds when the logger's interval or
# scan does (e.g. "2024-01-01 11:07:23.962"); TOA5 drops a zero fraction, so
# one file can mix both forms. Only these two exact forms are accepted, so
# malformed lines still read as NaT.
_TOA5_FRACTIONAL_FORMAT = DATA_TIME_FORMAT + ".%f"


def _parse_toa5_timestamps(raw: pd.Series) -> pd.Series:
    """Parse TOA5 TIMESTAMP strings, with or without fractional seconds."""
    dttm = pd.to_datetime(raw, format=DATA_TIME_FORMAT, errors="coerce")
    retry = dttm.isna() & raw.notna()
    if retry.any():
        dttm[retry] = pd.to_datetime(
            raw[retry], format=_TOA5_FRACTIONAL_FORMAT, errors="coerce"
        )
    return dttm


def _TOA5_date_formatter(df):

    dttm = _parse_toa5_timestamps(df["TIMESTAMP"])
    return df.drop(columns=["TIMESTAMP"]).set_index(
        pd.Index(data=dttm, name=TIME_INDEX_NAME)
    )


def _EddyPro_date_formatter(df):

    dttm = pd.to_datetime(
        df["date"] + " " + df["time"], format=DATA_TIME_FORMAT, errors="coerce"
    )
    return df.set_index(keys=pd.Index(data=dttm, name=TIME_INDEX_NAME))


DATE_FORMATTERS = {
    FileFormat.TOA5: _TOA5_date_formatter,
    FileFormat.EDDYPRO: _EddyPro_date_formatter,
}


def _toa5_line_timestamp(line: str) -> pd.Timestamp | None:
    """Parse a raw TOA5 data line's quoted TIMESTAMP field (column 0).

    None on any parse failure (malformed line, wrong field count, garbage
    text) — callers treat None as "can't compare this line".
    """
    try:
        raw = next(csv.reader([line], delimiter=","))[0]
        ts = _parse_toa5_timestamps(pd.Series([raw]))[0]
    except (StopIteration, IndexError, ValueError):
        return None
    return None if pd.isna(ts) else ts


def _eddypro_line_timestamp(line: str) -> pd.Timestamp | None:
    """Parse a raw EddyPro data line's date+time fields (tab-separated, fields 2, 3)."""
    fields = line.split("\t")
    try:
        return pd.to_datetime(f"{fields[2]} {fields[3]}", format=DATA_TIME_FORMAT)
    except (IndexError, ValueError):
        return None


LINE_TIMESTAMP_PARSERS = {
    FileFormat.TOA5: _toa5_line_timestamp,
    FileFormat.EDDYPRO: _eddypro_line_timestamp,
}

# Bytes read from the end of a master file to recover its last record's
# timestamp without loading the whole file. TOA5 flux-slow tables can run
# to 100+ float columns (several KB/line); EddyPro summary lines are much
# narrower. Generous on both sides — the read itself is cheap either way.
_TAIL_PEEK_BYTES = {FileFormat.TOA5: 65536, FileFormat.EDDYPRO: 16384}


def peek_last_timestamp(
    file_path, file_format: FileFormat | str
) -> pd.Timestamp | None:
    """Read the last data line's timestamp without parsing the whole file.

    Used by load_raw_data_since's tail-peek short-circuit, and public for
    callers that need "what's the newest record in this file" without a
    full parse (e.g. a file-splicing tool pre-filtering candidates).

    Returns None if no line in the peek window parses (e.g. a header-only
    file, or — defensively — a truncated in-progress write). Callers
    should treat None as "nothing to compare against": load_raw_data_since
    treats it the same as "last record predates start_date" (skip).
    """
    file_format = FileFormat(file_format)
    path = pathlib.Path(file_path)
    window = _TAIL_PEEK_BYTES[file_format]
    size = path.stat().st_size
    with open(path, "rb") as f:
        f.seek(max(0, size - window))
        tail = f.read()

    lines = [line for line in tail.decode(errors="ignore").splitlines() if line.strip()]
    parser = LINE_TIMESTAMP_PARSERS[file_format]
    for line in reversed(lines):
        ts = parser(line)
        if ts is not None:
            return ts
    return None


def load_raw_data_since(
    file_path: pathlib.Path,
    file_format: FileFormat | str,
    start_date: pd.Timestamp,
    **read_csv_kwargs,
) -> pd.DataFrame:
    """Load a raw TOA5/EddyPro file, skipping rows before start_date where possible.

    Performance-only variant of load_raw_data: a cheap tail-peek plus a
    byte-offset binary search (fluxcore.infrastructure.file_io.find_seek_offset)
    avoid parsing years of history that a start_date filter would just
    discard. Always produces the same result as calling load_raw_data and
    trimming to `df.index >= start_date` — on any error in the fast path,
    or if `read_csv_kwargs` are given (the fast path can't resolve column
    names for a headerless seeked read under e.g. usecols), this falls
    back to exactly that: a full load_raw_data call, trimmed.

    Args:
        file_path: path to the data file.
        file_format: 'TOA5' or 'EddyPro'.
        start_date: only rows at/after this timestamp are returned.
        **read_csv_kwargs: forwarded to load_raw_data on the fallback path
            only; any kwarg given always takes the fallback path.

    Returns:
        Time-indexed DataFrame containing only rows with index >= start_date.
    """
    file_format = FileFormat(file_format)
    if not read_csv_kwargs:
        try:
            return _load_raw_data_since_fast(
                file_path=file_path,
                file_format=file_format,
                start_date=start_date,
            )
        except Exception:
            logger.debug(
                "load_raw_data_since: fast path failed for %s, falling back to "
                "full read",
                file_path,
                exc_info=True,
            )

    df = load_raw_data(file_path=file_path, file_format=file_format, **read_csv_kwargs)
    return df[df.index >= start_date]


def _load_raw_data_since_fast(
    file_path: pathlib.Path,
    file_format: FileFormat,
    start_date: pd.Timestamp,
) -> pd.DataFrame:
    """Fast path for load_raw_data_since: tail-peek + binary search + seeked read."""
    layout = _LAYOUTS[file_format]
    parser = LINE_TIMESTAMP_PARSERS[file_format]

    last_ts = peek_last_timestamp(file_path, file_format)
    if last_ts is None or last_ts < start_date:
        return pd.DataFrame()

    n_header_lines = max(layout["header_lines"].values()) + 1
    low = file_io.header_end_offset(file_path, n_header_lines)
    high = pathlib.Path(file_path).stat().st_size

    def line_qualifies(line: str) -> bool | None:
        ts = parser(line)
        return None if ts is None else ts < start_date

    seek_offset = file_io.find_seek_offset(
        file_path=file_path, low=low, high=high, line_qualifies=line_qualifies
    )

    variable_row = layout["header_lines"]["variable"]
    names = file_io.read_lines(
        file_path=file_path,
        begin=variable_row,
        end=variable_row,
        sep=layout["separator"],
    )[0]

    df = file_io.read_csv_tail(
        file_path=file_path,
        layout=layout,
        names=names,
        seek_offset=seek_offset,
        on_bad_lines="skip",
    )
    df = DATE_FORMATTERS[file_format](df)
    return df[df.index >= start_date]


def get_data_loader(
    file_format: FileFormat | str, start_date: pd.Timestamp | None = None
):
    """Return a `load(file_path)` closure bound to file_format.

    If start_date is given, the closure uses load_raw_data_since (skips
    parsing rows before start_date where possible) instead of the default
    full-file load_raw_data.
    """
    file_format = FileFormat(file_format)

    def load(file_path):
        if start_date is not None:
            return load_raw_data_since(
                file_path=file_path, file_format=file_format, start_date=start_date
            )
        return load_raw_data(file_path=file_path, file_format=file_format)

    return load


def load_raw_header(file_path, file_format: FileFormat | str) -> dict:
    """Read a raw file's header rows, keyed by line type ('variable', 'units', etc).

    Non-numeric columns (per the format's layout) are dropped from every
    header row.
    """
    layout = _LAYOUTS[FileFormat(file_format)]
    header_dict = layout.get("header_lines")
    first = min(header_dict.values())
    rows = file_io.read_lines(
        file_path=file_path,
        begin=first,
        end=max(header_dict.values()),
        sep=layout["separator"],
    )
    result = {key: rows[line - first] for key, line in header_dict.items()}
    non_numeric = set(layout.get("non_numeric_cols", []))
    if "variable" in result and non_numeric:
        drop_indices = {i for i, v in enumerate(result["variable"]) if v in non_numeric}
        for key in ("variable", "units", "sampling"):
            if key in result:
                result[key] = [
                    v for i, v in enumerate(result[key]) if i not in drop_indices
                ]
    return result
