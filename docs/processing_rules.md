# fluxcore processing rules

DRAFT, 2026-12-17.

Most of what fluxcore does to the data is written in files you can read: each
site's own configs and the shared defaults shipped with fluxcore. This document
lists the rest: **rules that change the data but live only in the code**, so
that nothing that shapes the output is hidden. Each rule gives what happens, why,
and where it lives.

A rule belongs in code only if it holds everywhere, with virtually no
exceptions. Anything a site might need to do differently belongs in a config
file. When a rule here turns out to have exceptions, or could be written as
config, it should move to config.

## Where the readable rules are

| File | What it sets |
|---|---|
| Site L1 config (`<site>.yml`) | Which raw columns make each variable, their units, instruments, heights and dates |
| Site L2 config | The site's QC overrides: ranges, date exclusions, dependencies, logger flag checks, despiking, corrections, each with a comment giving the reason |
| Site L3 config | Flux preference, met series merges, soil arrays, the Ta used for CO2 |
| `configs/L2/_range_defaults.yml` | Default plausible range for every quantity |
| `configs/L2/_dependency_defaults.yml` | Default dependencies (sonic and IRGA diagnostics, net radiation, humidity-probe AH) |
| `configs/L3/_L3_defaults.yml` | Displacement fraction, L3 range bounds, default sonic–IRGA separation and soil properties, instrument geometry (path lengths, closed-path IRGAs) |
| `configs/canonical_quantities.yml` | The variable names, their units and long names |

The output records what ran: every L2 variable carries its resolved checks as
attributes (`range_check`, `exclude_dates`, `dependency_check`, `flag_check`,
`mad_filter`, plus any corrections), and every L3 store records where each
value came from and which facts were defaulted (`l3_*` attributes).

---

## L1: raw files to a homogenised store

L1 keeps the data as the logger recorded it, apart from the rules below. It
makes no corrections: those are L2 config.

### Reading raw files

| Rule | Why | Where |
|---|---|---|
| Where files overlap, the first file to supply a timestamp wins, in this order: the master file, then its backups newest first, then patch files newest first. The whole record comes from the winning file; records are never merged column by column. | The master is the logger's live file; patches only fill gaps and never override what the logger wrote. | `FileGroup.all_files`, `dataframe_builder` |
| Records stamped more than a year before the site's commissioning date, or more than a day in the future, are dropped (with a warning). | They can only come from a wrong logger clock (e.g. reset after a power loss). The year's margin keeps install and test records. Re-timing them is a patch, not a core fix. | `dataframe_builder.plausible_record_window` |
| Records not on the site's time-step grid are dropped; of duplicate timestamps, the first (highest-precedence) is kept. | An off-grid or corrupt timestamp would otherwise stretch the time axis. | `data_conditioning.condition_dataframe` |
| Timestamps mark the **end** of the period a record covers. | The logger convention. | throughout |

### Faster tables (e.g. a 10-minute soil table on a 30-minute site)

| Rule | Why | Where |
|---|---|---|
| Aggregated to the site's time step by each variable's statistic: mean, sum, minimum or maximum; an instantaneous value takes the record at the period's end; a quality flag takes its record furthest from 0. | A period is flagged if any of its records was. | `dataframe_builder`, `data_conditioning.aggregate_to_interval` |
| Only complete periods are kept: a period missing any record is dropped. | A partial sum would undercount; the same rule applies to every statistic. | `aggregate_to_interval` |
| A standard deviation, variance or covariance in a faster table is an error. | They can't be combined from shorter periods. | `dataframe_builder` |

### Building each variable

| Rule | Why | Where |
|---|---|---|
| Each input is converted from the units its site config states to the variable's canonical units. | One unit per quantity in every output. | `unit_conversions` registry |
| A variance input is square-rooted; outputs are standard deviations (`_Vr` becomes `_Sd`). | One spread statistic in every output. | `unit_conversions`, `variable_registry` |
| Diagnostic counts logged as valid samples are converted to invalid samples (number of samples minus the count). | One convention: 0 means no errors. | `unit_conversions.convert_diagnostic` |
| A variable with several inputs takes each input over its own `begin`/`end` period. | Joins logger or instrument changes into one series. | `dataframe_builder._merge_block` |
| The store spans the flux system's record (the current flux file plus every era stitched into the same variables); other data outside that span is trimmed. Gaps inside it are missing-value rows. | The store is a flux site's record, not a met station's. | `dataframe_builder` step 5 |

### Derived quantities

Every derived value keeps its source sensor's instrument and history, with the
period marked "calculated from" its sources.

| Rule | Why | Where |
|---|---|---|
| Where a humidity probe (one instrument and height) gives Ta and exactly one of RH or AH, the other is calculated. | Every probe gives Ta, RH and AH. | `derived_quantities.derive_missing_humidity` |
| Where a CO2 density is logged without a mole fraction, the mole fraction (in moist air) is calculated from it, Ta and pressure. L3 replaces it with the dry mole fraction. | Interim: the calculation is moving to L3. | `derived_quantities.derive_co2_mole_fraction` |
| Net radiation `Fn` is always calculated from the four components, even if the logger records one. | A logged Fn is either the same sum or from a second, disagreeing radiometer. | `derived_quantities.add_net_radiation` |
| A day/night indicator is calculated from sun position (time, latitude, longitude, elevation), never from a measured variable. | A QC check on radiation could otherwise depend on itself. | `derived_quantities.add_day_night_indicator` |
| Saturation vapour pressure uses Buck (1996) everywhere, not PyFluxPro's Tetens. | One formula throughout. | `calculations` |

---

## L2: quality control

### Which checks apply

| Rule | Why | Where |
|---|---|---|
| Each check is resolved separately for each variable: the site's own setting wins, then the shared dependency default, then the shared range default. A site that sets only a dependency still gets the default range. | Site files hold only what differs. | `resolve_qc_config` |
| A default whose variable, or one of whose sources, isn't in the site's data is dropped silently. A site's own entries must name real variables, or the build fails. | Lets one defaults file serve every kind of site without any site-specific logic in code. | `resolve_qc_config`, `validate_qc_config_variables` |
| A default range is looked up by quantity, then by instrument and statistic where the file splits them. Station pressure's range is the standard-atmosphere pressure at the site's elevation, ± the file's margin. | Pressure depends on altitude. | `resolve_default_range` |
| A location pattern in the dependency defaults (`AH_<location>`) applies to every sensor of that quantity at any height, unless an exact entry exists. | Sensor heights differ by site. | `_pattern_dependency` |

### How the checks run

| Rule | Why | Where |
|---|---|---|
| Corrections (absolute value, then linear, then wind-direction offset) are applied before any check, so checks see corrected data. | A check should judge the value as it will be published. | `L2_pipeline._apply_corrections` |
| Checks run in PyFluxPro's order: range, logger flag, excluded dates, despike (MAD), dependency. Each failing check overwrites the flag, so the flag shows the **last** check that failed. | PyFluxPro compatibility. | `L2_pipeline.apply_qc` |
| Only flag 0 (good) and 10 (corrected) keep a value; every other flag masks it. | | `domain/flags.py` |
| A dependency fails wherever a source is bad: its own final flag isn't good, including where it's simply missing. A source with no checks of its own fails only where it's missing. Variables are checked in dependency order; a cycle is an error. | A value is only as good as what it depends on. | `L2_pipeline.apply_qc`, `dependency_graph_order` |
| Logger flag variables used by a flag check are gates only: never masked, and given no flag of their own. | They aren't data. | `L2_pipeline` |
| The despike (MAD) filter can't test a variable's first and last records, so they pass. Incremental updates therefore hold back the newest record until its successor exists. | Otherwise every update would flag its newest record permanently. PyFluxPro masks them instead. | `L2_qc.mad_filter`, `build_L2_zarr` |

---

## L3: fluxes, merges and soil heat

| Rule | Why | Where |
|---|---|---|
| L3 runs a fixed sequence: Ta from the sonic, then the CO2 dry mole fraction, then fluxes from the covariances, then the final fluxes, then soil, then Fa, ET and L, then the remaining series. A merge runs the first time something needs it. | PyFluxPro's L3 order. | `L3_pipeline.apply_l3` |
| Ta from the sonic is calculated from virtual temperature and the merged AH. | PyFluxPro's TaFromTv. | `L3_pipeline`, `calculations` |
| Fluxes are calculated per sonic and IRGA period: 2D rotation, Massman frequency correction, then u*, Fm, Fh, Fe and Fco2. WPL is applied only to open-path IRGAs. | A closed-path IRGA measures in dry air or with its own correction. The list of closed-path models is in `_L3_defaults.yml`. | `L3_pipeline`, `calculations` |
| Massman uses the horizontal sonic–IRGA separation only; the vertical one is recorded but not used. | The method takes lateral separation. | `L3_pipeline` |
| Each final flux takes the calculated and the logged series in the site's `flux_preference` order. A flux listed in `drop_ingested` never uses the logged series, not even to fill gaps. | | `L3_pipeline` |
| In a merge, the first source with a value wins for each record. A record from a later source is flagged 25 and kept. | 25 means usable, from a fallback. | `L3_pipeline` |
| Soil heat flux is corrected for heat storage plate by plate, using each plate's own depth and sensors. Storage is calculated from each Ts candidate's own record before the first available is chosen. | A fallback sensor would otherwise put a spike into dTs/dt. | `L3_pipeline`, `profile_storage` |
| Fg is the mean of the arrays reporting. An array whose plate reports but whose Ts or Sws has nothing reporting is dropped from the mean (flag 26), never added uncorrected. | An uncorrected plate would bias the mean. | `L3_pipeline` |
| L3 range-checks only what it calculates: fluxes, Ta from the sonic, the CO2 mole fraction, storage-corrected Fg, Fa, ET and L. Merged and averaged series pass through as L2 left them. A rejected calculated flux is filled from the logged one. | Re-checking merged series against defaults would undo site L2 overrides. | `L3_pipeline` |
| Where a site fact is absent (canopy height, separation, soil properties), the network default from `_L3_defaults.yml` is used and recorded as defaulted; the caller's `geometry_policy` can allow, flag or forbid that. | Facts come from the network's metadata; defaults are visible in the output. | `resolve_L3_config` |

---

## Export (NetCDF)

| Rule | Why | Where |
|---|---|---|
| NetCDF is written only from a Zarr store, one file per year. Each year's `instrument` and `instrument_history` attributes are clipped to that year. | NetCDF is an export format, never a pipeline input. | `build_L1_nc`, `instrument_history` |

---

## Open questions

- **The flag shows the last check that failed, not the first.** Because the
  dependency check runs last, a value that is simply missing (flag 1), or was
  already rejected by its range (2) or an exclusion (6), is relabelled 23 when a
  source also fails. The value is masked either way; only the recorded reason
  changes. Seen 2026-12-17 when testing an RH-on-Ta dependency network-wide:
  about 465,000 missing, 32,000 range-rejected and 35,000 excluded RH records
  would have been relabelled 23. Worth deciding whether the first cause should
  be kept.
