#!/usr/bin/env python3
"""L1 site config: assemble SiteRuntimeConfig from a validated SiteConfig.

See L1_config_schema for what L1 is responsible for. This module is the
second half of loading an L1 config: name syntax, quantity/units checks, and
object assembly only; no external lookups. Two inputs are optional,
adapter-supplied data: `instrument_uris` (instrument name -> URI; omitted,
every `instrument_uri` is None) and `input_data_path` (where the site's raw
files live; required later by file_group_builder.build_file_groups). A third,
`input_patch_path`, is where the site's `.patch` gap-fill files live; None
means the site has none.

Two entry points:
    - build_runtime_config_from_file(file_path, input_data_path=None): raw
      site-config YAML in.
    - build_runtime_config(validated_config, instrument_uris=None,
      input_data_path=None): an already-validated (possibly adapter-enriched)
      SiteConfig in.
"""

import inspect
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from pydantic.dataclasses import dataclass as pydantic_dataclass

from fluxcore.domain.enums import (
    DEFAULT_FILE_FORMAT,
    DiagnosticType,
    FileFormat,
    FluxSystemType,
    LoggerType,
    StatisticType,
    VariableType,
)
from fluxcore.services.data.calculations import get_calculation
from fluxcore.services.metadata.canonical_quantity_registry import (
    CanonicalQuantityMetadata,
    build_canonical_quantity_registry,
)
from fluxcore.services.metadata.instrument_history import SonicIrgaSeparation
from fluxcore.services.metadata.L1_config_schema import (
    SiteConfig,
    validate_L1_config_structure,
)
from fluxcore.services.metadata.variable_name_parser import (
    ParsedVariableName,
    parse_variable_name,
)


@pydantic_dataclass(frozen=True)
class RawVariableMetadata:
    """Metadata for one input that feeds a canonical variable.

    Normally a raw column (raw_name, raw_units) in a file group. A
    calculated input (calculate_from) instead names the canonical variables
    its period is calculated from, and has no raw column or file.
    """

    raw_name: str | None
    raw_units: str | None
    file: str | None
    instrument: str | dict[str, str]
    begin: datetime | str | None = None
    end: datetime | str | None = None
    instrument_uri: str | dict[str, str | None] | None = None
    # Per input, not per variable: a variable stitched across a logger change
    # can switch counter direction (valid_count vs invalid_count) or raw
    # statistic (variance vs standard deviation) at the changeover.
    # statistic_type is the raw form (resolved: the input's own, else the
    # variable's); VariableDefinition.statistic_type is the variable's identity.
    diag_type: DiagnosticType | None = None
    statistic_type: StatisticType | None = None
    calculate_from: tuple[str, ...] | None = None


@pydantic_dataclass(frozen=True)
class VariableDefinition:
    """Complete definition of one canonical variable.

    Assembled by L1_config_builder from its raw inputs, canonical
    quantity metadata, and parsed name. variable_registry then flattens each
    of its raw inputs into a VariableSpec.
    """

    # Core identity
    variable_name: str
    quantity: str
    variable_type: VariableType

    # Physical metadata
    instrument: str | dict[str, str]
    height: float

    # Structural metadata
    raw_inputs: tuple[RawVariableMetadata, ...]
    canonical: CanonicalQuantityMetadata
    parsed_name_elems: ParsedVariableName

    # Optionals
    height_range: tuple[float, float] | None = None
    statistic_type: StatisticType | None = None
    instrument_uri: str | dict[str, str | None] | None = None


@dataclass(frozen=True)
class SiteRuntimeConfig:
    """Assembled runtime metadata for one site: variables, file formats, flux system."""

    site_name: str

    # Logger family per file group (the site config's file_formats values)
    logger_types: dict[str, LoggerType]

    flux_system: FluxSystemType
    flux_file: str

    custom_metadata: dict[str, dict[str, dict[str, str]]] | None

    variables: dict[str, VariableDefinition]

    # Adapter-populated: where this site's raw input files live. None on the
    # pure-core path (build_runtime_config_from_file) — same pattern as
    # instrument_uri. Required by file_group_builder.build_file_groups.
    input_data_path: Path | None = None

    # Adapter-populated: where this site's `.patch` gap-fill files live (see
    # file_group_builder.FileGroup). None, or a directory that doesn't
    # exist, means no patches.
    input_patch_path: Path | None = None

    # Adapter-populated: the current installation's sonic-to-IRGA separation,
    # put on the open-ended IRGA period of every compound variable's
    # instrument_history (where L3 reads it). None: not known, and L3 falls
    # back to its defaults. Part of the config hash, so a change rebuilds.
    irga_separation: SonicIrgaSeparation | None = None

    def get_logger_type(self, file_group: str) -> LoggerType:
        """Logger family that wrote file_group."""
        return self.logger_types[file_group]

    def get_file_format(self, file_group: str) -> FileFormat:
        """File format fluxcore reads file_group as."""
        return DEFAULT_FILE_FORMAT[self.get_logger_type(file_group)]

    def get_filename(self, file_group: str) -> str:
        """File group's master file name, e.g. 'Site_EC_flux.dat'."""
        return f"{file_group}.{self.get_file_format(file_group).extension}"

    @property
    def flux_filename(self) -> str:
        """Canonical flux filename."""
        return self.get_filename(self.flux_file)


def _check_statistic_matches_name(
    variable: str, parsed_name, statistic_type: StatisticType | None
) -> None:
    """Raise if the name's statistic suffix (Av, Sd, Vr ...) disagrees with config.

    The matching variable_type check (QC, Ct suffixes) is SiteConfig's
    enforce_name_type_consistency, which has already run on validated_config.
    """
    if parsed_name.statistic_id is None:
        return
    stat_from_name = StatisticType.from_suffix(parsed_name.statistic_id)
    if statistic_type != stat_from_name:
        raise ValueError(
            f"Variable '{variable}': name suffix '{parsed_name.statistic_id}'"
            f" implies statistic_type={stat_from_name.value!r}, but config"
            f" declares statistic_type={statistic_type!r}"
        )


def _check_no_repeated_instrument_era(
    variable: str, instruments: list[str | dict[str, str]]
) -> None:
    """Raise if an instrument returns after a changeover (e.g. A -> B -> A).

    Instrument history is keyed by instrument name, so a repeated era would
    silently overwrite the earlier one. Consecutive inputs sharing an
    instrument are one era (A -> A -> B is fine: e.g. two old-logger columns
    from one sensor, then its replacement).
    """
    if isinstance(instruments[0], dict):
        sequences = {
            alias: [inst[alias] for inst in instruments] for alias in instruments[0]
        }
    else:
        sequences = {"instrument": instruments}

    for role, sequence in sequences.items():
        eras = [
            inst for i, inst in enumerate(sequence) if i == 0 or inst != sequence[i - 1]
        ]
        if len(set(eras)) < len(eras):
            raise ValueError(
                f"Variable '{variable}': {role} returns to an earlier instrument "
                f"({' -> '.join(sequence)}); instrument history cannot represent "
                "a repeated era"
            )


def _check_calculation(
    variable: str,
    quantity: str,
    sources: list[str],
    validated_config: SiteConfig,
) -> None:
    """Raise unless `sources` supply exactly the registered calculation's inputs.

    A calculated input uses the calculation registered for the variable's
    quantity (services.data.calculations); its parameters are canonical
    quantities, so the sources' quantities must match them one to one.
    """
    calculation = get_calculation(quantity)
    if calculation is None:
        raise ValueError(
            f"Variable '{variable}': no calculation is registered for quantity "
            f"'{quantity}', so it cannot have a calculated input"
        )
    # A calculation of averages from averages: the physical relationships
    # don't carry over to standard deviations, sums or counters.
    if validated_config.variables[variable].statistic_type != StatisticType.AVG:
        raise ValueError(
            f"Variable '{variable}': only an average variable can have a "
            "calculated input"
        )
    for source in sources:
        if validated_config.variables[source].statistic_type != StatisticType.AVG:
            raise ValueError(
                f"Variable '{variable}': calculate_from source '{source}' is "
                "not an average variable"
            )
    required = set(inspect.signature(calculation).parameters)
    supplied = [parse_variable_name(source).quantity for source in sources]
    if sorted(supplied) != sorted(required):
        raise ValueError(
            f"Variable '{variable}': calculating '{quantity}' needs one variable "
            f"each of {sorted(required)}; calculate_from {sources} supplies "
            f"{sorted(supplied)}"
        )


def _resolve_instrument_uri(
    instrument: str | dict[str, str],
    instrument_uris: dict[str, str | None],
) -> str | dict[str, str] | None:
    """Resolve instrument name(s) to enrichment URI(s); None if unresolved.

    Pure lookup against an already-resolved map — this function makes no
    external calls itself. Producing the map (e.g. from a network's
    instrument vocabulary) is
    the caller's responsibility; an empty/omitted map simply leaves every
    instrument_uri as None.

    Args:
        instrument: raw instrument name(s) from the config.
        instrument_uris: name -> URI map, or empty if none available.
    """
    if isinstance(instrument, dict):
        return {alias: instrument_uris.get(name) for alias, name in instrument.items()}
    return instrument_uris.get(instrument)


def build_runtime_config(
    validated_config: SiteConfig,
    instrument_uris: dict[str, str | None] | None = None,
    input_data_path: Path | None = None,
    input_patch_path: Path | None = None,
    irga_separation: SonicIrgaSeparation | None = None,
) -> SiteRuntimeConfig:
    """Build a SiteRuntimeConfig from a structurally-validated SiteConfig.

    Performs name-syntax, quantity-existence, and units checks as part of
    assembly, raising on the first failure found. No external lookups are
    made here — `instrument_uris` is optional, adapter-supplied enrichment;
    instruments referenced in `validated_config` but absent from the map
    simply resolve to instrument_uri=None. Likewise,
    `input_data_path` is optional adapter-supplied data (where this site's
    raw files live); left None, callers requiring it (e.g.
    file_group_builder.build_file_groups) will raise.

    Args:
        validated_config: structurally-validated SiteConfig.
        instrument_uris: optional name -> URI map for enrichment.
        input_data_path: optional path to this site's raw input files.
        input_patch_path: optional path to this site's `.patch` files.
        irga_separation: optional sonic-to-IRGA separation of the current
            installation (northward, eastward, vertical; m).

    Returns:
        Immutable SiteRuntimeConfig.
    """
    instrument_uris = instrument_uris or {}

    canonical_metadata = build_canonical_quantity_registry()

    custom_metadata = (
        validated_config.custom_metadata.model_dump()
        if validated_config.custom_metadata
        else None
    )

    site_variables = {}
    for variable, raw_cfg in validated_config.variables.items():
        # Parse the variable name (syntax validation)
        parsed_name_elems = parse_variable_name(variable)

        _check_statistic_matches_name(
            variable, parsed_name_elems, raw_cfg.statistic_type
        )

        # Ensure the quantity exists in canonical metadata
        quantity = parsed_name_elems.quantity
        if quantity not in canonical_metadata.quantities:
            raise ValueError(
                f"Variable '{variable}': canonical quantity '{quantity}' not found"
            )

        # Resolve its output (ensure canonical fields are correct for
        # variances, QC vals etc)
        quantity_canonical_metadata = canonical_metadata.resolve_metadata(
            quantity=quantity,
            variable_type=raw_cfg.variable_type,
            statistic_type=raw_cfg.statistic_type,
        )

        # Each input's raw statistic: its own if declared, else the variable's.
        input_statistics = [
            cfg.statistic_type or raw_cfg.statistic_type
            for cfg in raw_cfg.input_variables
        ]

        # Validate that each input's declared units are acceptable for this
        # quantity in the input's own raw statistic (a variance input needs
        # squared units even on a standard-deviation variable). COUNTER
        # variables are skipped — their units field is a placeholder
        # ("dimensionless"); the meaningful unit (valid_count vs
        # invalid_count) is carried by diag_type and validated separately.
        if raw_cfg.variable_type != VariableType.COUNTER:
            for cfg, input_statistic in zip(
                raw_cfg.input_variables, input_statistics, strict=True
            ):
                if cfg.calculated:
                    continue
                valid_units = canonical_metadata.resolve_metadata(
                    quantity=quantity,
                    variable_type=raw_cfg.variable_type,
                    statistic_type=input_statistic,
                ).valid_input_units
                if cfg.units not in valid_units:
                    raise ValueError(
                        f"Variable '{variable}' input '{cfg.name}': "
                        f"units '{cfg.units}' is not valid for quantity "
                        f"'{quantity}'. Expected one of: {valid_units}"
                    )

        for cfg in raw_cfg.input_variables:
            if cfg.calculated:
                _check_calculation(
                    variable, quantity, cfg.calculate_from, validated_config
                )

        _check_no_repeated_instrument_era(
            variable, [cfg.instrument for cfg in raw_cfg.input_variables]
        )

        # Assemble per-input metadata
        raw_inputs = tuple(
            RawVariableMetadata(
                raw_name=cfg.name,
                raw_units=cfg.units,
                instrument=cfg.instrument,
                file=cfg.file,
                begin=cfg.begin,
                end=cfg.end,
                instrument_uri=_resolve_instrument_uri(cfg.instrument, instrument_uris),
                diag_type=cfg.diag_type,
                statistic_type=None if cfg.calculated else input_statistic,
                calculate_from=(tuple(cfg.calculate_from) if cfg.calculated else None),
            )
            for cfg, input_statistic in zip(
                raw_cfg.input_variables, input_statistics, strict=True
            )
        )

        first_input = raw_cfg.input_variables[0]

        site_variables[variable] = VariableDefinition(
            variable_name=variable,
            quantity=parsed_name_elems.quantity,
            variable_type=raw_cfg.variable_type,
            instrument=first_input.instrument,
            height=raw_cfg.height,
            height_range=raw_cfg.height_range,
            statistic_type=raw_cfg.statistic_type,
            raw_inputs=raw_inputs,
            canonical=quantity_canonical_metadata,
            parsed_name_elems=parsed_name_elems,
            instrument_uri=raw_inputs[0].instrument_uri,
        )

    return SiteRuntimeConfig(
        site_name=validated_config.site,
        logger_types=validated_config.logger_types,
        flux_system=validated_config.flux_system,
        flux_file=validated_config.flux_file,
        custom_metadata=custom_metadata,
        variables=site_variables,
        input_data_path=input_data_path,
        input_patch_path=input_patch_path,
        irga_separation=irga_separation,
    )


def build_runtime_config_from_file(
    file_path: Path,
    input_data_path: Path | None = None,
    input_patch_path: Path | None = None,
) -> SiteRuntimeConfig:
    """Assemble a SiteRuntimeConfig from a site YAML file.

    Structural validation plus assembly only, with no enrichment: every
    variable's instrument_uri is None. An adapter that validates instruments
    or resolves URIs builds its own SiteConfig and calls build_runtime_config.

    `input_data_path` is where this site's raw files live; pass it to get a
    runnable config in one call. Left None, callers requiring it (e.g.
    file_group_builder.build_file_groups) will raise.

    Args:
        file_path: absolute path to the site config YAML.
        input_data_path: optional path to this site's raw input files.
        input_patch_path: optional path to this site's `.patch` files.

    Returns:
        Immutable SiteRuntimeConfig.
    """
    validated_config = validate_L1_config_structure(file=file_path)
    return build_runtime_config(
        validated_config,
        input_data_path=input_data_path,
        input_patch_path=input_patch_path,
    )
