#!/usr/bin/env python3
"""Run L3 over a site's L2 Zarr store, writing a whole-history L3 Zarr store.

A store-to-store transform like build_L2_zarr: reads {site}_L2.zarr, resolves
the site's L3 config against the store's own facts (L3_config_schema), runs
L3_pipeline.apply_l3 and writes {site}_L3.zarr. Full rebuild only for now: an
incremental update() is to follow (the storage terms need the record before
each new one, so it will read a one-record lookback).
"""

import logging
import pathlib

import xarray as xr

from fluxcore.infrastructure import file_io
from fluxcore.orchestration import L3_pipeline, incremental_zarr
from fluxcore.services.metadata import L3_config_schema
from fluxcore.services.metadata.L3_config_schema import (
    GeometryPolicy,
    L3ConfigSchema,
)

logger = logging.getLogger(__name__)

PROCESSING_LEVEL = "L3"


def build(
    l3_config: L3ConfigSchema,
    output_dir: pathlib.Path | str,
    l2_dir: pathlib.Path | str,
    geometry_policy: GeometryPolicy = GeometryPolicy.ALLOW,
) -> pathlib.Path:
    """Build a single, whole-history L3 Zarr store for a site (full rebuild).

    Args:
        l3_config: the site's own L3 config (load_L3_config). Its site names
            the stores ({site}_L2.zarr in, {site}_L3.zarr out).
        output_dir: directory to write the L3 store into.
        l2_dir: directory containing the source L2 store.
        geometry_policy: allow / flag / forbid Massman geometry and soil
            properties from network defaults (see L3_config_schema).

    Returns:
        Path to the L3 Zarr store written.
    """
    site = l3_config.site
    store_path = incremental_zarr.store_path_for(site, output_dir, PROCESSING_LEVEL)
    l2_path = incremental_zarr.store_path_for(site, l2_dir, "L2")

    ds = xr.open_zarr(l2_path)
    defaults = L3_config_schema.load_L3_defaults()
    resolved = L3_config_schema.resolve_L3_config_from_dataset(
        l3_config, ds, geometry_policy=geometry_policy, defaults=defaults
    )
    ds = L3_pipeline.apply_l3(ds, resolved, defaults)
    ds.attrs["processing_level"] = PROCESSING_LEVEL
    ds.attrs["config_hash"] = incremental_zarr.hash_config(
        l3_config, defaults, str(geometry_policy)
    )
    ds = file_io.serialize_dataset_attrs(ds=ds)
    file_io.write_zarr(ds=ds, store_path=store_path)
    return store_path
