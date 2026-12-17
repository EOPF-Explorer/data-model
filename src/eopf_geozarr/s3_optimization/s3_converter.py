"""Top-level Sentinel-3 -> GeoZarr conversion.

Covers OLCI (L1 EFR/ERR, L2 LFR/LRR) and SLSTR (L1 RBT, L2 LST). Products listed in
``MULTISCALE_SPECS`` get a native-grid multiscale pyramid in ``/measurements``; RBT keeps
its per-view ``/measurements/<view>`` groups without multiscales.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING, Any, cast

import rioxarray  # noqa: F401
import structlog
import zarr
from zarr_cm import LayoutObject, MultiscalesAttrs, Transform

from eopf_geozarr.conversion import utils
from eopf_geozarr.conversion.utils import SType, build_convention_attrs, strip_cf_grid_mapping
from eopf_geozarr.data_api.s3_olci import Sentinel3OlciRoot
from eopf_geozarr.s3_optimization.olci_band_mapping import (
    OLCI_BANDS_BY_PRODUCT,
    OLCI_MARKER_BANDS,
)
from eopf_geozarr.s3_optimization.s3_multiscale import (
    SWATH_DIMS,
    reduce_swath,
)
from eopf_geozarr.zarr_io import read_documents

if TYPE_CHECKING:
    from collections.abc import Collection

    import xarray as xr
    from zarr.core.common import JSON

log = structlog.get_logger()


@dataclass(frozen=True)
class S3MultiscaleSpec:
    """A group that gets a multiscale pyramid, as input to `generic_multiscales`."""

    base_path: str
    """Group holding the pyramid levels, e.g. `/measurements`."""
    scale_levels: tuple[int, ...]
    """Levels used for the generation of multiscales. The avaiable data is saved as r0, with the others are coarsened from the level before them."""

    @property
    def finest_key(self) -> str:
        return f"r{self.scale_levels[0]}"


OLCI_PRODUCTS: set[SType] = {SType.LFR, SType.LRR, SType.EFR, SType.ERR}
SLSTR_PRODUCTS: set[SType] = {SType.RBT, SType.LST}

# bands block-averaged into the `/measurements` multiscale levels, per product type (all OLCI and SLSTR LST)
S3_MS_BANDS_BY_PRODUCT: dict[SType, tuple[str, ...] | tuple[str]] = OLCI_BANDS_BY_PRODUCT | {
    SType.LST: ("lst",)
}

_FOUR_MS_LEVELS = S3MultiscaleSpec(
    base_path="/measurements",
    scale_levels=(0, 1, 2, 3),
)
_THREE_MS_LEVELS = S3MultiscaleSpec(
    base_path="/measurements",
    scale_levels=(0, 1, 2),
)

MULTISCALE_SPECS: dict[SType, S3MultiscaleSpec] = {
    # OLCI
    SType.LFR: _FOUR_MS_LEVELS,
    SType.LRR: _THREE_MS_LEVELS,
    SType.EFR: _FOUR_MS_LEVELS,
    SType.ERR: _THREE_MS_LEVELS,
    # SLSTR
    SType.LST: _THREE_MS_LEVELS,
}


def is_sentinel3_olci_dataset(group: zarr.Group) -> bool:
    """Return True if *group* is a Sentinel-3 OLCI L1 (EFR/ERR) or L2 (LFR/LRR) product.

    Detection is structural: the group must validate against
    ``Sentinel3OlciRoot`` and its ``measurements`` group must contain one of
    ``OLCI_MARKER_BANDS`` (the first L1 radiance band or the first L2 band).

    Detection is intentionally conservative: ``Sentinel3OlciRoot`` uses a
    closed member set and requires the standard EOPF root attrs, so a
    product with extra top-level groups or missing root metadata fails
    validation and is treated as "not OLCI". It covers OLCI only (there is
    no SLSTR data-API model); the CLI and the CPM writer route all Sentinel-3
    products with :func:`eopf_geozarr.cpm.routing.looks_like_sentinel3` instead.
    """
    try:
        model = Sentinel3OlciRoot.from_stored_metadata_json(read_documents(group))
    except Exception as e:
        # Classify, never raise: reading the documents can fail with types
        # other than ValidationError on malformed or unexpected stores, and
        # any failure simply means "not a recognised OLCI product".
        log.debug("Not an OLCI dataset", error=str(e))
        return False
    try:
        members = model.measurements.members
    except KeyError:
        return False
    return any(band in members for band in OLCI_MARKER_BANDS)


def s3_native_multiscales(
    spec: S3MultiscaleSpec,
    base_resolution_dataset: xr.Dataset,
    output_group: zarr.Group,
    spatial_chunk: int,
    bands: Collection[str],
    enable_sharding: bool = True,
    compression_level: int = 3,
) -> dict[str, Any]:
    """Sentinel-3 (OLCI and SLSTR LST) multiscales calculated on the native sensor grid.

    *bands* are the variables which will be block-averaged by `reduce_swath`, e.g.
    ``S3_MS_BANDS_BY_PRODUCT[product_type]`` (the OLCI bands, or ``("lst",)`` for SLSTR LST).

    Enforcing to not accept the packing of data in Sentinel-3 processing. Always setting `scale_offset_codec=False` (even though its the default).
    """

    base_path, scale_levels = spec.base_path, spec.scale_levels
    pyramid_dims = SWATH_DIMS

    # rename and save to measurements/r300m
    log.info("Writing native-resolution measurements", shape=dict(base_resolution_dataset.sizes))

    base_resolution_dest_level_name = f"r{scale_levels[0]}"
    base_resolution_dest_level_path = f"{base_path}/{base_resolution_dest_level_name}"

    # Write base resolution dataset
    encoding = utils.create_uniform_encoding(
        base_resolution_dataset,
        enable_sharding=enable_sharding,
        compression_level=compression_level,
        chunk_and_shard_coords=True,
        scale_offset_codec=False,
    )

    ds_out = utils.stream_write_dataset(
        base_resolution_dataset,
        path=base_resolution_dest_level_path,
        group=output_group,
        encoding=encoding,
    )

    # creating metadata base fir later ingestion
    dst_processed_groups: dict[str, Any] = {base_resolution_dest_level_path: ds_out}

    resampling_method = "average"

    # predefined layout asset
    layout_: list[dict[str, Any]] = [{"asset": base_resolution_dest_level_name}]

    # calculate MS levels with native grid
    log.info("Generating overview levels", n_levels=len(scale_levels))
    current = base_resolution_dataset

    for source_level, dest_level in pairwise(scale_levels):
        src_level_name = f"r{source_level}"

        dest_level_name = f"r{dest_level}"
        dest_level_path = f"{base_path}/{dest_level_name}"

        downsampled_dataset = utils._rechunk_ds(
            reduce_swath(current, factor=2, dims=pyramid_dims, bands=bands),
            spatial_chunk=spatial_chunk,
        )

        log.info(
            "Writing overview",
            group=f"measurements/{dest_level_name}",
            shape=dict(downsampled_dataset.sizes),
        )
        encoding = utils.create_uniform_encoding(
            downsampled_dataset,
            enable_sharding=enable_sharding,
            compression_level=compression_level,
            chunk_and_shard_coords=True,
            scale_offset_codec=False,
        )
        ds_out = utils.stream_write_dataset(
            downsampled_dataset,
            path=dest_level_path,
            group=output_group,
            encoding=encoding,
        )

        current = downsampled_dataset

        dst_processed_groups[dest_level_path] = ds_out
        # Nominal factor (ratio of pixel spacings), not the ratio of shapes: boundary="trim"
        # gives e.g. 305 -> 152 px at r720m. Intentional, see #313.
        transform: Transform = {
            "scale": [2, 2],
            "translation": [0.0, 0.0],
        }
        lo = {
            "asset": dest_level_name,
            "derived_from": src_level_name,
            "transform": transform,
        }

        layout_.append(lo)

    # deal with encodings/layout/MS-metadata
    # Get the parent group (it was created when writing the resolution groups).
    # `output_group[base_path]` is typed `Array | Group`; `base_path` always
    # addresses a group (the reflectance parent), so verify that at runtime.
    parent_group = output_group[base_path]
    if not isinstance(parent_group, zarr.Group):
        raise TypeError(
            f"expected a zarr.Group at {base_path!r}, got {type(parent_group).__name__}"
        )

    # LayoutObject is a TypedDict (no validation); zarr_cm validates in build_convention_attrs
    layout: list[LayoutObject] = [LayoutObject(**lo) for lo in layout_]
    ms: MultiscalesAttrs = {"layout": layout, "resampling_method": resampling_method}

    conv = build_convention_attrs(multiscales=ms, spatial=None, crs=None)
    parent_group.attrs.update(cast("dict[str, JSON]", conv))

    # add it as none here to be recognized later and can be created as a zarr root with necessary metadata
    dst_processed_groups[base_path] = None

    return dst_processed_groups


def fix_cpm__latlon_attrs(dataset: xr.Dataset) -> xr.Dataset:
    """Make the ``latitude``/``longitude`` attributes consistent with each other.

    Some CPM products ship only one of the two coordinates with its scaling
    attributes. Every attribute present on only one coordinate is copied to the
    other (if its in `_PACKING_ATTRS` AND if they have a matching `dtype`); ``valid_min``/``valid_max`` get the target coordinate's own range
    instead of the other coordinate's values.

    Returns a shallow copy with the fixed attributes. Remove once the CPM
    writes both coordinates consistently.
    """
    _PACKING_ATTRS = frozenset(
        {"scale_factor", "add_offset", "fill_value", "_FillValue", "valid_min", "valid_max"}
    )
    _LATLON_VALID_RANGES = {
        "latitude": {"valid_min": -90_000_000, "valid_max": 90_000_000},
        "longitude": {"valid_min": -180_000_000, "valid_max": 180_000_000},
    }
    dataset = dataset.copy()
    lat_attrs = dataset["latitude"].attrs
    lon_attrs = dataset["longitude"].attrs

    # compute both directions before mutating either dict
    # also apply check for _PACKING_ATTRS to pre-filter to_fill
    to_fill = (
        ("latitude", lat_attrs, lon_attrs, (lon_attrs.keys() - lat_attrs.keys()) & _PACKING_ATTRS),
        ("longitude", lon_attrs, lat_attrs, (lat_attrs.keys() - lon_attrs.keys()) & _PACKING_ATTRS),
    )

    # check if any of the attrs are not covered by the other one and only add log warning then
    for name, target, source, missing in to_fill:
        if missing:
            # verify that both samples whose metadata will get adapted have the same `dtype`
            # otherwise the applied metadata application will make the endproduct even more incorrect as mismatched dtypes and scaling amplifies the incorrect metadata assignment
            src_dtype, trgt_dtype = source.get("dtype"), target.get("dtype")
            if src_dtype and trgt_dtype and src_dtype != trgt_dtype:
                log.warning(
                    "Mis-matching or incomplete `dtypes` between data arrays, will skip this sample as a dtype conversion is out of scope",
                    source_dtype=src_dtype,
                    target_dtype=trgt_dtype,
                )
            else:
                log.warning(
                    "Applying CPM-related bug fix to add attrs", missing=missing, target=name
                )
                valid_range = _LATLON_VALID_RANGES[name]
                for key in missing:
                    target[key] = valid_range.get(key, source[key])

    return dataset


def convert_s3_optimized(
    dt_input: xr.DataTree,
    *,
    output_path: str,
    enable_sharding: bool = False,
    spatial_chunk: int = 1024,
    compression_level: int = 3,
) -> xr.DataTree:
    """Convert a Sentinel-3 OLCI or SLSTR DataTree to an optimized GeoZarr store.

    Supported product types are ``OLCI_PRODUCTS`` (EFR, ERR, LFR, LRR) and
    ``SLSTR_PRODUCTS`` (RBT, LST); any other type raises ``ValueError``. For the
    types in ``MULTISCALE_SPECS`` (all OLCI products and LST) the ``/measurements``
    group is written as a native-grid multiscale pyramid (``r0``, ``r1``, ...) of the
    bands in ``S3_MS_BANDS_BY_PRODUCT``;
    all other groups, including every RBT group, are rechunked and copied as they are.

    Unlike `convert_s2_optimized` and `create_generic_geozarr_dataset`, there is
    no ``scale_offset_codec`` option: the packed int32/uint32 variables (lat/lon,
    geometry angles) do not round-trip through the float32 decoding of the
    scale_offset codecs, so Sentinel-3 is always written in the CF layout. The CPM
    writer (`eopf_geozarr.cpm.writer`) rejects ``scale_offset_codec=True`` for
    this pipeline by adding `scale_offset_codec=False` to each call of the `Packing`.
    """
    start_time = time.time()

    processed_groups: dict[str, xr.Dataset | None] = {}
    output_group: zarr.Group = zarr.open_group(output_path)

    product_type = SType.from_datatree(dt_input)
    if product_type is None or (
        product_type not in OLCI_PRODUCTS and product_type not in SLSTR_PRODUCTS
    ):
        raise ValueError(
            f"Need to have a fitting `product_type` to match `OLCI_PRODUCTS` or `SLSTR_PRODUCTS`. Current `product_type`=={product_type}"
        )

    # rechunk everything
    for group_path in dt_input.groups:
        if group_path == "/":
            continue

        group_node = dt_input[group_path]

        # Skip parent groups that have children (only process leaf groups)
        if (
            hasattr(group_node, "children")
            and len(group_node.children) > 0
            and len(group_node.data_vars) == 0
        ):
            # this catches empty groups which have children but no data variables themselves. This allows the (theoretical)
            # application of the gener_rechunker to S3 OLC data products as they tend to have data variables on
            # /measurements or other groups, while also having an orphan as a child.
            # This extended check does not limit other products, as verified by the test suite.
            # As in the S2 multiscales, the parent is recorded as `None`, so that
            # `updated_root_consolidation` handles it (e.g. consolidates `/measurements` of
            # S3 SLSTR). Only parents with a written descendant exist in the output store.
            if any(len(node.data_vars) > 0 for node in group_node.descendants):
                processed_groups[group_path] = None
            continue

        base_dataset = group_node.to_dataset()

        # Skip empty groups
        if not base_dataset.data_vars:
            log.info("Skipping empty group", group_path=group_path)
            continue

        log.info("Copying original group", group_path=group_path)

        # proj/spatial are the only georeferencing written: drop any CF grid
        # mapping the input carries (#352)
        dataset = utils._rechunk_ds(strip_cf_grid_mapping(base_dataset), spatial_chunk)

        is_measurement_group = group_path == "/measurements"

        # this is a CPM fixing function call to also apply scaling to lat/lon coordinates if only a single one of them is scaled
        # once cpm fixes this issue this function call should be removed
        if is_measurement_group and {"latitude", "longitude"} <= dataset.variables.keys():
            dataset = fix_cpm__latlon_attrs(dataset)

        if is_measurement_group and product_type in MULTISCALE_SPECS:
            # select the multiscale spec: resolution-dependent for OLCI; for SLSTR only LST has one (RBT has none)
            multiscale_spec = MULTISCALE_SPECS[product_type]

            ms_measurement_processed_groups = s3_native_multiscales(
                multiscale_spec,
                base_resolution_dataset=dataset,
                output_group=output_group,
                spatial_chunk=spatial_chunk,
                bands=S3_MS_BANDS_BY_PRODUCT[product_type],
                enable_sharding=enable_sharding,
                compression_level=compression_level,
            )

            # add to processed_groups
            processed_groups.update(ms_measurement_processed_groups)

        else:
            encoding = utils.create_uniform_encoding(
                dataset,
                enable_sharding=enable_sharding,
                compression_level=compression_level,
                chunk_and_shard_coords=True,
                scale_offset_codec=False,
            )

            # Write dataset -> does NOT add geo metadata
            ds_out = utils.stream_write_dataset(
                dataset,
                path=group_path,
                group=output_group,
                encoding=encoding,
            )
            processed_groups[group_path] = ds_out

    # root/sub-root level consolidation and attribute handling
    utils.updated_root_consolidation(dt_input, output_path, processed_groups)

    # Create result DataTree
    result_dt = utils.create_result_datatree(output_path)

    total_time = time.time() - start_time
    log.info("Optimization complete", duration_seconds=round(total_time, 2))

    utils.optimization_summary(dt_input, result_dt, output_path)

    return result_dt
