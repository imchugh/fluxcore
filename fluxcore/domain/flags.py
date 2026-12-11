#!/usr/bin/env python3
"""Quality-control flag codes: one table for every processing level.

A {var}_QCFlag value says why a value is missing, or where it came from: 0 is
good, and every other code is listed here. The codes are PyFluxPro's where it
has one, so flags read the same as in its output; 23-26 are fluxcore's own,
in numbers PyFluxPro doesn't use. A code means the same thing at every level,
so a new one is added here, never in a level's own module, and its name (the
word written to flag_meanings) is unique.
"""

# name (the flag_meanings word) -> code
FLAG_CODES: dict[str, int] = {
    "missing": 1,
    "range_check": 2,
    "exclude_dates": 6,
    "flag_check": 9,  # the logger's own QC flag
    "corrected": 10,  # an L2 correction applied: the value is usable
    "L3_range_check": 16,  # PyFluxPro's L3 range check
    "dependency_check": 23,
    "mad_filter": 24,
    # L3: a merge took its value from a source after the first (for a flux:
    # the non-preferred one); for Fg/Ts/Sws, an array used a fallback sensor.
    "fallback": 25,
    # L3, Fg only: an array's plate reported but its Ts or Sws list had
    # nothing reporting, so the array was left out of the mean.
    "soil_array_dropped": 26,
}

# The codes each level writes.
L2_FLAGS = (
    "missing",
    "range_check",
    "exclude_dates",
    "flag_check",
    "corrected",
    "dependency_check",
    "mad_filter",
)
L3_FLAGS = ("missing", "L3_range_check", "fallback", "soil_array_dropped")

# Codes whose value is kept: everything else is masked to NaN.
GOOD_CODES = (
    0,
    FLAG_CODES["corrected"],
    FLAG_CODES["fallback"],
    FLAG_CODES["soil_array_dropped"],
)

if len(set(FLAG_CODES.values())) != len(FLAG_CODES):
    raise ValueError("FLAG_CODES reuses a code")


def flag_attrs(names) -> dict:
    """CF flag_values and flag_meanings for a level's codes, with 0 as good."""
    codes = sorted((FLAG_CODES[name], name) for name in names)
    return {
        "flag_values": [0] + [code for code, _ in codes],
        "flag_meanings": " ".join(["good"] + [name for _, name in codes]),
    }
