"""fluxcore: eddy covariance processing core (raw logger files -> L1/L2/L3 Zarr).

The names below are the supported API: entry points, contract objects, and
introspection of fluxcore's own domain. Anything reached by a deeper import
(fluxcore.<subpackage>...) is internal and may change without notice.
"""

from fluxcore.domain.constants import DATA_TIME_FORMAT, SITE_PLACEHOLDER
from fluxcore.domain.enums import (
    DEFAULT_FILE_FORMAT,
    DiagnosticType,
    FileFormat,
    FluxSystemType,
    LoggerType,
    StatisticType,
    VariableType,
)
from fluxcore.domain.flags import FLAG_CODES
from fluxcore.orchestration import (
    build_L1_nc,
    build_L1_zarr,
    build_L2_nc,
    build_L2_zarr,
    build_L3_zarr,
)
from fluxcore.orchestration.dataframe_builder import build_dataframe_from_context
from fluxcore.orchestration.dataset_builder import build_dataset_from_context
from fluxcore.orchestration.run_from_file import run_L1, run_L2
from fluxcore.services.data import profile_storage
from fluxcore.services.data.calculations import get_calculation
from fluxcore.services.data.raw_data_loader import (
    get_data_loader,
    load_raw_data,
    load_raw_data_since,
    load_raw_header,
    peek_last_timestamp,
)
from fluxcore.services.metadata.canonical_quantity_registry import (
    CanonicalQuantityMetadata,
    build_canonical_quantity_registry,
)
from fluxcore.services.metadata.file_group_builder import (
    FileGroup,
    get_variables_from_file,
)
from fluxcore.services.metadata.instrument_history import SonicIrgaSeparation
from fluxcore.services.metadata.L1_config_builder import (
    SiteRuntimeConfig,
    build_runtime_config,
    build_runtime_config_from_file,
)
from fluxcore.services.metadata.L1_config_schema import (
    SiteConfig,
    validate_all,
    validate_L1_config_structure,
)
from fluxcore.services.metadata.L2_config_schema import (
    RangeCheckSpec,
    SiteQCConfig,
    VariableQCSpec,
    load_dependency_defaults,
    load_qc_config,
    load_range_defaults,
    lookup_default_range,
    resolve_default_range,
    resolve_qc_config,
)
from fluxcore.services.metadata.L3_config_schema import (
    GeometryPolicy,
    L3ConfigSchema,
    load_L3_config,
    validate_L3_config_structure,
)
from fluxcore.services.metadata.site_metadata_builder import (
    SiteContext,
    SiteMetadata,
    build_site_metadata_from_file,
)
from fluxcore.services.metadata.variable_name_parser import parse_variable_name
from fluxcore.services.metadata.variable_registry import VariableSpec

__all__ = [
    # Level builders (modules): build/update a Zarr store, export NetCDF
    "build_L1_nc",
    "build_L1_zarr",
    "build_L2_nc",
    "build_L2_zarr",
    "build_L3_zarr",
    "build_dataframe_from_context",
    "build_dataset_from_context",
    # Standalone file-in entry points: one control file per site per level
    "run_L1",
    "run_L2",
    # Contract objects
    "CanonicalQuantityMetadata",
    "FileGroup",
    "L3ConfigSchema",
    "RangeCheckSpec",
    "SiteConfig",
    "SiteContext",
    "SiteMetadata",
    "SiteQCConfig",
    "SiteRuntimeConfig",
    "SonicIrgaSeparation",
    "VariableQCSpec",
    "VariableSpec",
    # Assembling contract objects from configs
    "build_runtime_config",
    "build_runtime_config_from_file",
    "build_site_metadata_from_file",
    "load_L3_config",
    "load_qc_config",
    "validate_L3_config_structure",
    "validate_L1_config_structure",
    "validate_all",
    # Domain vocabulary
    "DATA_TIME_FORMAT",
    "FLAG_CODES",
    "DEFAULT_FILE_FORMAT",
    "DiagnosticType",
    "FileFormat",
    "FluxSystemType",
    "GeometryPolicy",
    "LoggerType",
    "SITE_PLACEHOLDER",
    "StatisticType",
    "VariableType",
    # Domain introspection
    "build_canonical_quantity_registry",
    "get_calculation",
    "load_dependency_defaults",
    "load_range_defaults",
    "lookup_default_range",
    "parse_variable_name",
    "profile_storage",
    "resolve_default_range",
    "resolve_qc_config",
    # Reading raw files
    "get_data_loader",
    "get_variables_from_file",
    "load_raw_data",
    "load_raw_data_since",
    "load_raw_header",
    "peek_last_timestamp",
]
