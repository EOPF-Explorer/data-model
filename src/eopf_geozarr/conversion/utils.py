"""Utility functions for GeoZarr conversion."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from enum import StrEnum
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    Protocol,
    TypedDict,
    TypeGuard,
    cast,
    runtime_checkable,
)

import numpy as np
import structlog
import xarray as xr
import zarr
import zarr_cm
from pyproj import CRS
from pyproj.exceptions import CRSError
from zarr_cm import GeoProjAttrs, MultiConventionAttrs, MultiscalesAttrs, SpatialAttrs
from zarr_cm import geo_proj as geo_proj_cm
from zarr_cm import spatial as spatial_cm

from eopf_geozarr.conversion import constants, encoding_utils, fs_utils
from eopf_geozarr.cpm.routing import product_type_of
from eopf_geozarr.data_api.geozarr.types import (
    XARRAY_ENCODING_KEYS,
    XarrayDataArrayEncoding,
)

if TYPE_CHECKING:
    from collections.abc import Hashable, Iterable, Sequence


from importlib.util import find_spec

DISTRIBUTED_AVAILABLE = find_spec("distributed") is not None

# Sentinel: distinguish "no explicit fill_value" from a legitimate `None`.
UNSET: Any = object()

# Dimension names that represent a "band-like" axis (polarization) to allow a per-"band" sharding if they extend beyond ram
# purposedly doeStn inlcude the 'band' option to not impleemnt on small enOugh arrays
BAND_LIKE_DIM_NAMES = frozenset({"polarization"})

log = structlog.get_logger()


GeoTransform = tuple[float, float, float, float, float, float]
"""Affine transform as GDAL-style 6-tuple `(a, b, c, d, e, f)`."""
Bbox = tuple[float, float, float, float]
"""Bounding box `(xmin, ymin, xmax, ymax)`."""


class SType(StrEnum):
    # detection based on the filename or stac_discovery/propertied/product:type
    # cropping of filename to 12 chars to remove right trailing filename which might contaminate the detection
    # S1
    GRD = "GRD"
    SLC = "SLC"
    OCN = "OCN"

    # S2
    L1C = "L1C"
    L2A = "L2A"

    # S3 - OLCI
    LFR = "LFR"
    LRR = "LRR"
    EFR = "EFR"
    ERR = "ERR"

    # S3 - SLSTR
    RBT = "RBT"
    FRP = "FRP"
    LST = "LST"

    @classmethod
    def from_filename(cls, filename: str | None) -> SType | None:
        if not filename:
            return None
        head = filename.rstrip("/").rsplit("/", 1)[-1][:12]
        for member in cls:
            if member.value in head:
                return member
        return None

    @classmethod
    def from_stac_discovery(cls, stac: object) -> SType | None:
        """Product type from a root `stac_discovery` attribute.

        Its `product:type` property is read first (e.g. `S02MSIL2A`), then its
        STAC `id` (e.g. `S2A_MSIL2A_...`). Returns None when `stac` is not a
        mapping or neither value names a known type.
        """
        if not isinstance(stac, Mapping):
            return None
        stac_mapping = cast("Mapping[str, object]", stac)
        properties = stac_mapping.get("properties")
        candidates: list[object] = [stac_mapping.get("id")]
        if isinstance(properties, Mapping):
            candidates.insert(0, cast("Mapping[str, object]", properties).get("product:type"))
        for candidate in candidates:
            if isinstance(candidate, str) and (found := cls.from_filename(candidate)) is not None:
                return found
        return None

    @classmethod
    def from_datatree(cls, dt: xr.DataTree) -> SType | None:
        """Product level from `stac_discovery` `product:type`, else from the tree name.

        A tree opened from a Zarr store has no name, so the name alone is not enough.
        """
        return cls.from_filename(product_type_of(dt)) or cls.from_filename(dt.name)


def _has_regular_xy_grid(dataset: xr.Dataset) -> bool:
    """Whether `dataset` has x/y coordinates with at least two pixels along each axis.

    Then the pixel size is known and `_transform_from_coordinates` can be called.
    """
    return (
        "x" in dataset.coords
        and "y" in dataset.coords
        and len(dataset.coords["x"].values) >= 2
        and len(dataset.coords["y"].values) >= 2
    )


def _transform_from_coordinates(dataset: xr.Dataset) -> GeoTransform:
    """Affine transform of the dataset's x/y grid. Requires `_has_regular_xy_grid(dataset)`."""
    x_coords = dataset.coords["x"].values
    y_coords = dataset.coords["y"].values
    pixel_size_x = float(np.abs(x_coords[1] - x_coords[0]))
    pixel_size_y = float(np.abs(y_coords[1] - y_coords[0]))
    # Coordinates are pixel centres; the transform origin is the outer pixel edge.
    x_min = float(x_coords.min()) - pixel_size_x / 2
    y_max = float(y_coords.max()) + pixel_size_y / 2
    return (pixel_size_x, 0.0, x_min, 0.0, -pixel_size_y, y_max)


def _bbox_from_coordinates(dataset: xr.Dataset) -> list[float]:
    """Outer pixel edges ``[xmin, ymin, xmax, ymax]`` of the dataset's x/y grid.

    Falls back to the coordinate extent when the grid has fewer than two pixels
    along an axis, because the pixel size is then unknown.
    """
    if not _has_regular_xy_grid(dataset):
        return _coordinate_extent(dataset)

    pixel_size_x, _, x_min, _, neg_pixel_size_y, y_max = _transform_from_coordinates(dataset)
    x_max = x_min + dataset.sizes["x"] * pixel_size_x
    y_min = y_max + dataset.sizes["y"] * neg_pixel_size_y
    return [x_min, y_min, x_max, y_max]


def _rio_transform(dataset: xr.Dataset) -> GeoTransform:
    """Affine transform from the rio accessor.

    Raises AttributeError, TypeError or ValueError when the dataset has no usable
    one; check `_has_rio_transform(dataset)` first.
    """
    rio_value = dataset.rio.transform
    if callable(rio_value):
        rio_value = rio_value()
    # rio transform value is dynamically typed; it is iterable at runtime.
    rio_iter = cast("tuple[float, ...]", tuple(rio_value))  # pyright: ignore[reportArgumentType]
    a, b, c, d, e, f = (float(value) for value in rio_iter[:6])
    return (a, b, c, d, e, f)


def _has_rio_transform(dataset: xr.Dataset) -> bool:
    """Whether `_rio_transform(dataset)` can be called."""
    try:
        _rio_transform(dataset)
    except (AttributeError, TypeError, ValueError):
        return False
    return True


def _has_spatial_transform(dataset: xr.Dataset) -> bool:
    """Whether `_preferred_spatial_transform(dataset)` can be called."""
    return _has_regular_xy_grid(dataset) or _has_rio_transform(dataset)


def _rio_transform_matches_coordinates(
    transform: GeoTransform, coordinate_transform: GeoTransform
) -> bool:
    """Check whether rio-derived metadata matches the current x/y grid."""
    return all(np.isclose(a, b) for a, b in zip(transform, coordinate_transform, strict=False))


def _preferred_spatial_transform(dataset: xr.Dataset) -> GeoTransform:
    """Prefer rio metadata only when it matches the current coordinate grid.

    Requires `_has_spatial_transform(dataset)`.
    """
    if not _has_rio_transform(dataset):
        return _transform_from_coordinates(dataset)
    rio_transform = _rio_transform(dataset)
    if not _has_regular_xy_grid(dataset):
        return rio_transform

    coordinate_transform = _transform_from_coordinates(dataset)
    if not all(value == 0 for value in rio_transform) and _rio_transform_matches_coordinates(
        rio_transform, coordinate_transform
    ):
        return rio_transform
    return coordinate_transform


def _band_like_dim_index(var_data: xr.DataArray) -> int | None:
    """Index of the band-like dimension (see `BAND_LIKE_DIM_NAMES`) of `var_data`.

    Only arrays with more than two dimensions can have one; returns None otherwise
    or when no dimension is band-like.
    """
    if len(var_data.dims) <= 2:
        log.info(
            "Band-like dimension index is only looked up for arrays with more than two dimensions",
            dims=var_data.dims,
            band_like_dim=BAND_LIKE_DIM_NAMES,
        )
    else:
        for i, dim in enumerate(var_data.dims):
            if dim in BAND_LIKE_DIM_NAMES:
                return i
    return None


def _rechunk_ds(ds: xr.Dataset, spatial_chunk: int) -> xr.Dataset:
    chunks = {dim: (min(spatial_chunk, size)) for dim, size in ds.sizes.items()}
    return ds.chunk(chunks)


def _rechunk_iterable(
    iterable: Iterable, encoding: dict[str, XarrayDataArrayEncoding]
) -> dict[Hashable, xr.DataArray]:
    collector: dict[Hashable, xr.DataArray] = {}
    for var_name, var_data in iterable:
        if str(var_name) in encoding:
            var_encoding = encoding[str(var_name)]

            # If sharding is enabled, rechunk based on shard dimensions
            shards_encoding = var_encoding.get("shards")
            chunks_encoding = var_encoding.get("chunks")
            if shards_encoding is not None:
                target_chunks = shards_encoding  # Use shard dimensions for rechunking
            elif chunks_encoding is not None:
                target_chunks = chunks_encoding  # Fallback to chunk dimensions
            else:
                # No specific chunking needed, use original variable
                collector[var_name] = var_data
                continue

            # Create chunk dict using the actual dimensions of the variable
            if len(var_data.dims) == len(target_chunks):
                chunk_dict = dict(zip(var_data.dims, target_chunks, strict=True))

                # Rechunk the variable to match the target dimensions
                collector[var_name] = var_data.chunk(chunk_dict)
            else:
                raise ValueError(
                    f"Given dataarray '{var_name}' with dimension '{var_data.dims}' has different shape than chunks '{target_chunks}'"
                )
        else:
            # No specific chunking needed, use original variable
            collector[var_name] = var_data
    return collector


def _is_bbox(value: object) -> TypeGuard[Sequence[float]]:
    """Whether *value* is a ``spatial:bbox``: a list or tuple of four numbers.

    ``spatial:bbox`` is read from stored metadata, so its type is not known
    statically; this verifies the shape at runtime rather than asserting it.
    """
    return (
        isinstance(value, (list, tuple))
        and len(value) == 4
        and all(isinstance(v, (int, float)) for v in value)
    )


def _as_bbox(value: Sequence[float]) -> Bbox:
    """Return *value* as a 4-tuple of floats. Requires `_is_bbox(value)`."""
    return (float(value[0]), float(value[1]), float(value[2]), float(value[3]))


def _has_proj_crs(attrs: Mapping[str, Any]) -> bool:
    """Whether a group's attributes declare a CRS with ``proj:code``, ``proj:wkt2`` or ``proj:projjson``."""
    return (
        isinstance(attrs.get("proj:code"), str)
        or isinstance(attrs.get("proj:wkt2"), str)
        or isinstance(attrs.get("proj:projjson"), dict)
    )


def _crs_from_attrs(attrs: Mapping[str, Any]) -> CRS:
    """Resolve a pyproj CRS from a group's ``proj:*`` attributes. Requires `_has_proj_crs(attrs)`.

    Uses ``proj:code``, else ``proj:wkt2``, else ``proj:projjson``. Raises
    `pyproj.exceptions.CRSError` for a malformed value, since the attributes come
    from stored metadata.
    """
    code = attrs.get("proj:code")
    if isinstance(code, str):
        return CRS.from_user_input(code)
    wkt2 = attrs.get("proj:wkt2")
    if isinstance(wkt2, str):
        return CRS.from_wkt(wkt2)
    return CRS.from_json_dict(attrs["proj:projjson"])


def optimization_summary(dt_input: xr.DataTree, dt_output: xr.DataTree, output_path: str) -> None:
    """Print optimization summary statistics."""
    # Count groups
    input_groups = len(dt_input.groups) if hasattr(dt_input, "groups") else 0
    output_groups = len(dt_output.groups) if hasattr(dt_output, "groups") else 0

    log.info(
        "OPTIMIZATION SUMMARY",
        input_groups=input_groups,
        output_groups=output_groups,
        output_path=output_path,
        groups=[g for g in dt_output.groups if g != "."],
    )


def create_result_datatree(output_path: str) -> xr.DataTree:
    """Create result DataTree from written output."""
    storage_options = fs_utils.get_storage_options(output_path)
    return xr.open_datatree(
        output_path,
        engine="zarr",
        chunks="auto",
        storage_options=storage_options,
    )


def slc_root_assets_are_faulty(assets: object, subroots: set[str] | None) -> bool:
    """CPM 3.0.0 writes root `stac_discovery/assets` for a single burst only -> incorrent.

    Faulty = at least one burst subroot is not referenced by any root asset. Missing/non-dict assets count as faulty (keeps the previous purge-and-refill behaviour as I would rather purge and reconstrct correctly than keep incorrect data).
    """
    if not subroots:
        return False
    if not isinstance(assets, Mapping):
        return True
    referenced = {
        asset["href"].strip("/").split("/", 1)[0]
        for asset in assets.values()
        if isinstance(asset, Mapping) and _is_store_href(asset.get("href"))
    }
    return not {s.strip("/") for s in subroots} <= referenced


def updated_root_consolidation(
    dt_input: xr.DataTree,
    output_path: str,
    datasets: Mapping[str, object],
    additional_consolidate_paths: list[str] | None = None,
) -> None:
    """
    Simple root-level and sub-root level metadata consolidation with proper zarr group creation.
    Consolidation has to happen from child first to prevent possible overwriting issues if root is consolidated first.
    The root (and subroot) metadata is written from `dt_input.attrs`, so product-specific STAC
    additions (e.g. the S2 assets) have to be applied to them before calling this function.
    Three steps have to be done to achieve a uniform processing of all modes:
        1.) Create consolidated 'measurement' groups for S1, S2 (in reflectance), and S3
        2.) Consolidate any additional groups which are added (this is reserved for multiscale groups)
        3.) Fill in `stac_discovery/assets` of any product:
                - S1 fill in `subroot`/measurments (in root) and /measurements (in subroots) and ignore stac_assets anywhere else
                - S2 fill in multiscale assets and ingested missing ones
            Write metadata for subroots (first) and roots, and consolidate subroots OR root.
            Every `stac_discovery` asset of a band array (measurements and multiscale levels,
            see `band_array_paths`) gets its STAC `statistics`.
    Note: Nothing may write group attributes after this call, else the root's consolidated metadata becomes stale
    """
    product_type = SType.from_datatree(dt_input)
    if product_type is None:
        log.warning("Couldnt determine `product_type` from `dt_input`. ")

    # this might be a potential issue for s3, as many paths added to output_path are '/*' which will lead to '*//*'
    output_path = output_path.rstrip("/")

    def _group_url(group_path: str) -> str:
        return f"{output_path}/{group_path.strip('/')}"

    # step 1: consolidate all /measurements (inlcuding subroots and S2 reflectance)
    for group_path in datasets:
        _, _, name = group_path.rstrip("/").rpartition("/")
        if name == "measurements":
            zarr.consolidate_metadata(_group_url(group_path), zarr_format=constants.ZARR_FORMAT)

    # step 2: consolidate any additional groups (multiscales, ...) which are passed to this function
    if additional_consolidate_paths:
        for additional_path in additional_consolidate_paths:
            zarr.consolidate_metadata(
                _group_url(additional_path), zarr_format=constants.ZARR_FORMAT
            )

    # step 3: add metadata to subroots and roots, consolidated either one
    # subroot groups are only present for s1, and we need to consolidate its measurements with /subgroup/measurements
    # its guaranteed, that this is the deepest consolidation for the dtree, above it is only the subroot
    subroot_groups = get_subroots(dt_input.groups)

    # SLC is wrong on stac_discovery/assets in root so its dropped and refilled entirely
    if product_type == SType.SLC:
        if slc_root_assets_are_faulty(
            dt_input.attrs.get("stac_discovery", {}).get("assets"), subroot_groups
        ):
            log.warning(
                "SLC products carry faulty stac_discovery/assets in CPM 3.0.0 (only a single burst) so they need to be purged"
            )
            dt_input.attrs.setdefault("stac_discovery", {})["assets"] = {}
        else:
            log.info(
                "SLC root stac_discovery/assets reference all bursts, so no purge is triggered."
            )

    # define which groups are scanned for adding the `stac_discovery`/`assets`, similar structure as the `additional_consolidate_paths`
    # Not attribute controllable from function level but hard-coded to /measurements + additional_consolidate_paths (which includes added mutliscales needed to be exposed on STAC)
    stac_asset_paths = (
        additional_consolidate_paths
        if additional_consolidate_paths is not None
        else ["/measurements"]
    )

    # apply generic addition of missing stac assets to root zarr.json
    # -> fill in multiscales/injected bands for S2 and missing/incomplete ones for S1
    extend_stac_discovery_metadata(
        datasets=datasets,
        dt_attributes=dt_input.attrs,
        product_type=product_type,
        stac_asset_paths=stac_asset_paths,
    )

    # apply generic addition of missing stac assets to sub-root zarr.json
    # -> eg S1 SLC and GRD subroots which were missing/completly incomplete
    if subroot_groups:
        for subroot in subroot_groups:
            # by filtering as a prefix and start with, we guard against possible `x/subroot/array` cases, which possibly arrive with OCN
            prefix = f"{subroot.rstrip('/')}/"
            subroot_datasets = {k: v for k, v in datasets.items() if k.startswith(prefix)}
            subroot_stac_asset_paths = [f"{prefix}measurements"]
            extend_stac_discovery_metadata(
                datasets=subroot_datasets,
                dt_attributes=dt_input[subroot].attrs,
                product_type=product_type,
                stac_asset_paths=subroot_stac_asset_paths,
            )

    # STAC statistics of the band assets (measurements and multiscale levels). Asset hrefs
    # are relative to the store root (also in S1 subroots), so the statistics are computed
    # once for root and subroots.
    stac_attrs = {
        group: dt_input[group].attrs if group else dt_input.attrs
        for group in ("", *sorted(subroot_groups or ()))
    }
    statistics = compute_array_statistics(
        output_path,
        band_array_paths(
            output_path,
            {path for attrs in stac_attrs.values() for path in stac_asset_array_paths(attrs)},
        ),
    )

    if subroot_groups:
        for subroot in subroot_groups:
            # add spatial and stac related metadata
            write_store_root_metadata(
                _group_url(subroot),
                attrs=cast(
                    "dict[str, dict[str, Any]]",
                    with_stac_asset_statistics(stac_attrs[subroot], statistics),
                ),
            )

            # consolidate the subroot itself
            zarr.consolidate_metadata(_group_url(subroot), zarr_format=constants.ZARR_FORMAT)

    # also add the geo and stac metadata to the root
    write_store_root_metadata(
        output_path,
        attrs=cast(
            "dict[str, dict[str, Any]]", with_stac_asset_statistics(stac_attrs[""], statistics)
        ),
    )

    # consolidate metadata in root OR in each subroot
    if not subroot_groups:
        zarr.consolidate_metadata(output_path, zarr_format=constants.ZARR_FORMAT)


def write_store_root_metadata(output_path: str, attrs: dict[str, dict[str, Any]]) -> None:
    """Function wrapper for calling two metadata writing functions to add geo and stac metadata to zarr groups."""
    write_store_geo_metadata(output_path, input_root_attrs=attrs)
    write_store_stac_metadata(output_path, input_root_attrs=attrs)


def get_subroots(groups: tuple[str, ...]) -> set[str] | None:
    subroots = set()
    for path in groups:
        parent, _, name = path.rstrip("/").rpartition("/")
        if name in constants.SUBROOT_MARKERS and parent and parent not in subroots:
            subroots.add(parent)
    return subroots or None


def strip_cf_grid_mapping(dataset: xr.Dataset) -> xr.Dataset:
    """
    Return a copy of *dataset* without the CF grid mapping (GeoZarr V0); the
    input is not modified (EOPF-Explorer/data-model#352).

    The `proj` and `spatial` conventions are the output's only georeferencing,
    so the grid-mapping variables (any variable a `grid_mapping` attribute or
    encoding names, and a `spatial_ref` variable holding CF grid-mapping
    attributes) are dropped, and `grid_mapping` is removed from the dataset's
    attributes and from every variable's attributes and encoding. rioxarray's
    `write_crs` adds them, so a dataset that was reprojected through rioxarray
    needs this before it is written.

    The CRS is not lost: when the dataset has none of the proj convention
    keys (`proj:code`, `proj:wkt2`, `proj:projjson`; a legacy `proj:epsg` does
    not count), the grid mapping's CRS is carried over as the `proj`
    convention attributes before the grid mapping is dropped, and the proj
    declaration is added to the dataset's existing `zarr_conventions`.
    """
    names: set[str] = set()
    reference = dataset.variables.get("spatial_ref")
    if reference is not None and not {"crs_wkt", "grid_mapping_name", "spatial_ref"}.isdisjoint(
        reference.attrs
    ):
        names.add("spatial_ref")
    for holder in (dataset.attrs, *(v.attrs for v in dataset.variables.values())):
        if isinstance(holder.get("grid_mapping"), str):
            names.add(holder["grid_mapping"])
    for variable in dataset.variables.values():
        if isinstance(variable.encoding.get("grid_mapping"), str):
            names.add(variable.encoding["grid_mapping"])
    names = {name for name in names if name in dataset.variables}
    attrs = {key: value for key, value in dataset.attrs.items() if key != "grid_mapping"}
    # the convention's own keys, as the validator reads them (a legacy
    # `proj:epsg` is not a declaration)
    if names and geo_proj_cm.CONVENTION_KEYS.isdisjoint(dataset.attrs):
        crs = dataset.rio.crs
        if crs is not None:
            carried = dict(build_convention_attrs(spatial=None, crs=CRS.from_user_input(crs)))
            # extend the declared conventions rather than replace them
            declared = list(attrs.get("zarr_conventions") or [])
            uuids = {entry.get("uuid") for entry in declared if isinstance(entry, dict)}
            carried_conventions = cast("list[dict[str, Any]]", carried.pop("zarr_conventions", []))
            declared.extend(
                entry for entry in carried_conventions if entry.get("uuid") not in uuids
            )
            attrs = {**attrs, **carried, "zarr_conventions": declared}
    out = dataset.drop_vars(sorted(names))
    out = out.copy(deep=False)
    out.attrs = attrs
    for variable in out.variables.values():
        variable.attrs = {k: v for k, v in variable.attrs.items() if k != "grid_mapping"}
        variable.encoding = {k: v for k, v in variable.encoding.items() if k != "grid_mapping"}
    return out


def _node_transform_from_coordinates(dataset: xr.Dataset) -> GeoTransform:
    """Affine transform from array indices to the x/y node coordinates.

    For a node-registered grid, index `(0, 0)` is at `(x[0], y[0])`: the coordinates
    are not moved by a half cell. Requires `_has_regular_xy_grid(dataset)`.
    """
    x_coords = dataset.coords["x"].values
    y_coords = dataset.coords["y"].values
    step_x = float(x_coords[1] - x_coords[0])
    step_y = float(y_coords[1] - y_coords[0])
    return (step_x, 0.0, float(x_coords[0]), 0.0, step_y, float(y_coords[0]))


def _coordinate_extent(dataset: xr.Dataset) -> list[float]:
    """Extent ``[xmin, ymin, xmax, ymax]`` of the x/y coordinate values."""
    x_coords = dataset.coords["x"].values
    y_coords = dataset.coords["y"].values
    return [
        float(x_coords.min()),
        float(y_coords.min()),
        float(x_coords.max()),
        float(y_coords.max()),
    ]


def write_dataset_geo_metadata(
    dataset: xr.Dataset,
    crs: CRS | str | int | None = None,
    registration: Literal["pixel", "node"] = "pixel",
) -> xr.Dataset:
    """
    Return a copy of the dataset with geographic metadata added; `dataset` is not modified.
    Requires a crs or a dataset from which a CRS can be derived.

    The metadata is the `proj` and `spatial` convention attributes only: no
    CF grid mapping (`spatial_ref` variable, `grid_mapping` attributes) is
    written (EOPF-Explorer/data-model#352).

    Args:
        dataset: Dataset to add metadata to
        crs: Coordinate Reference System to use (if None, attempts to detect from dataset)
        registration: `spatial:registration` of the grid. With `"pixel"`, the x/y
            coordinates are cell centres, and `spatial:bbox` and `spatial:transform`
            refer to the outer cell edges. With `"node"`, the values are at the x/y
            coordinates, and `spatial:bbox` and `spatial:transform` refer to these
            coordinates (e.g. the Sentinel-2 sun and viewing angle grids).

    Returns:
        The dataset with the metadata, or an unchanged copy if no CRS is found.
    """
    # Shallow copy: new variables with their own attrs and encoding, data is shared.
    dataset = dataset.copy(deep=False)

    # Use provided CRS or try to detect from dataset
    if crs is None:
        for var in dataset.data_vars.values():
            if hasattr(var, "rio") and var.rio.crs:
                crs = var.rio.crs
                break
            if "proj:epsg" in var.attrs:
                epsg = var.attrs["proj:epsg"]
                crs = CRS.from_epsg(epsg)
                break

    if crs is not None:
        # a CRS given as a string or EPSG code, which `rio.write_crs` used to take
        crs = CRS.from_user_input(crs)
        has_xy_dims = "x" in dataset.dims and "y" in dataset.dims
        # The proj: and spatial: zarr conventions at dataset level

        # Assemble spatial convention data
        spatial_data: spatial_cm.SpatialAttrs = {
            "spatial:dimensions": ["y", "x"],  # Required field
            "spatial:registration": registration,
        }

        # Calculate and add spatial bbox if coordinates are available
        if "x" in dataset.coords and "y" in dataset.coords:
            if registration == "node":
                spatial_data["spatial:bbox"] = _coordinate_extent(dataset)
                if _has_regular_xy_grid(dataset):
                    spatial_data["spatial:transform"] = list(
                        _node_transform_from_coordinates(dataset)
                    )
            else:
                spatial_data["spatial:bbox"] = _bbox_from_coordinates(dataset)

                if _has_spatial_transform(dataset):
                    spatial_transform = _preferred_spatial_transform(dataset)
                    # Only add spatial:transform if we have valid transform data (not all zeros)
                    if not all(t == 0 for t in spatial_transform):
                        spatial_data["spatial:transform"] = list(spatial_transform)

            # Add spatial shape if data variables exist. Take it from the x/y
            # dimensions: the first variable is not always on the grid.
            if dataset.data_vars:
                if has_xy_dims:
                    spatial_data["spatial:shape"] = [dataset.sizes["y"], dataset.sizes["x"]]
                else:
                    first_var = next(iter(dataset.data_vars.values()))
                    if first_var.ndim >= 2:
                        height, width = first_var.shape[-2:]
                        spatial_data["spatial:shape"] = [height, width]

        # Build validated spatial + proj convention attrs (data + CMOs) via zarr-cm
        dataset.attrs.update(build_convention_attrs(spatial=spatial_data, crs=crs))

    return dataset


def stream_write_dataset(
    dataset: xr.Dataset,
    *,
    path: str,
    group: zarr.Group,
    encoding: dict[str, XarrayDataArrayEncoding],
    add_geo_metadata: bool = False,
    rechunk_coordinates: bool = True,
    crs: CRS | str | int | None = None,
    registration: Literal["pixel", "node"] = "pixel",
) -> xr.Dataset:
    """
    Stream write a lazy dataset with advanced chunking and sharding.

    This is where the magic happens: all the lazy downsampling operations
    are executed as the data is streamed to storage with optimal performance.

    Args:
        dataset: Dataset to write
        path: Output path for dataset
        group: Zarr Group in which `dataset` will be written
        encoding: Encoding dictionary for variables
        add_geo_metadata: Boolean if geozarr spec metadata should be added to the group
        rechunk_coordinates: Boolean if the coordinates of this group should be chunked and subsequentially be sharded
        crs: CRS info to be added
        registration: `spatial:registration` of the grid, used with
            `add_geo_metadata` (see `write_dataset_geo_metadata`)

    Returns:
        Written dataset
    """
    # Check if level already exists
    if path in group:
        log.info(
            "Level path {} already exists. Skipping write.",
            dataset_path=path,
        )
        # The zarr backend accepts a zarr `Store` here at runtime, but xarray's
        # `open_dataset` stub only types the first arg as path/buffer/datastore.
        return xr.open_dataset(
            group.store,  # type: ignore[arg-type]
            engine="zarr",
            chunks={},
            decode_coords="all",
            group=path,
            mask_and_scale=False,
        )

    log.info("Streaming computation and write to {}", dataset_path=path)
    log.info("Variables", variables=list(dataset.data_vars.keys()))

    # Rechunk dataset to align with encoding
    dataset = rechunk_dataset_for_encoding(
        dataset, encoding, rechunk_coordinates=rechunk_coordinates
    )

    if add_geo_metadata:
        dataset = write_dataset_geo_metadata(dataset, crs=crs, registration=registration)

    # No CF grid mapping reaches the output (#352); its encoding entries go
    # with the variables
    dataset = strip_cf_grid_mapping(dataset)
    encoding = {name: enc for name, enc in encoding.items() if name in dataset.variables}

    # Sanitize NaN values in dataset attributes before writing
    dataset = fs_utils.sanitize_dataset_attributes(dataset)

    # Write with streaming computation and progress tracking
    # The to_zarr operation will trigger all lazy computations

    write_job = dataset.to_zarr(
        store=group.store,
        mode="w",
        consolidated=False,
        zarr_format=constants.ZARR_FORMAT,
        encoding=encoding,
        group=path,
        compute=False,  # Create job first for progress tracking
    )
    write_job = write_job.persist()

    if DISTRIBUTED_AVAILABLE:
        try:
            import distributed

            # Try to get current client for better status monitoring
            try:
                client = distributed.Client.current()
                # client.compute is untyped (returns Any); verify we got a
                # Future rather than asserting it with a cast.
                future = client.compute(write_job)
                if not isinstance(future, distributed.Future):
                    raise TypeError(f"expected a distributed.Future, got {type(future).__name__}")
                log.info("Using distributed client for write job monitoring")

                try:
                    distributed.progress(future, notebook=False)
                except Exception as progress_error:
                    log.warning("Could not display progress bar: {}", e=progress_error)

                # Get result and raise if computation failed
                future.result()
            except ValueError:
                # No current client, fall back to regular distributed.progress
                log.info("No distributed client available, using regular progress")
                distributed.progress(write_job, notebook=False)
                write_job.compute()

        except Exception as e:
            log.warning("Could not use distributed features: {}", e=e)
            write_job.compute()
    else:
        log.info("Writing zarr file...")
        write_job.compute()

    log.info("Streaming write complete for dataset {}", dataset_path=path)
    return dataset


def rechunk_dataset_for_encoding(
    dataset: xr.Dataset,
    encoding: dict[str, XarrayDataArrayEncoding],
    rechunk_coordinates: bool = False,
) -> xr.Dataset:
    """
    Rechunk dataset variables to align with sharding dimensions when sharding is enabled.

    When using Zarr v3 sharding, Dask chunks must align with shard dimensions to avoid
    checksum validation errors.

    rechunk_coordinates: bool
        allows (primarily) the sharding of coordinate arrays, usually not too relevant but
        takes effect for large 2dim coordinate arrays eg. lat/lon S3A OLCI LFR
    """
    if rechunk_coordinates:
        # Create new dataset with rechunked variables, also sharding coordinates
        rechunked_vars = _rechunk_iterable(iterable=dataset.data_vars.items(), encoding=encoding)
        rechunked_cords = _rechunk_iterable(iterable=dataset.coords.items(), encoding=encoding)

        return xr.Dataset(rechunked_vars, coords=rechunked_cords, attrs=dataset.attrs)
    # Create new dataset with rechunked variables, preserving coordinates
    rechunked_vars = _rechunk_iterable(iterable=dataset.data_vars.items(), encoding=encoding)

    return xr.Dataset(rechunked_vars, coords=dataset.coords, attrs=dataset.attrs)


def get_chunking_for_encoding(
    var_data: xr.DataArray, shard_along_smallest_dimension: bool = False
) -> tuple[int, ...]:
    """
    requires a prior rechunking of the dataset by calling _rechunk_ds() to rechunk non-metadata arrays to spatial_chunk
    get a tuple of maximal chunksize for the dataarray
    -> (spatial_chukn, spatial_chukn) for spatial arrays
    -> (x, y, z, ..) for multidimensional metadata arrays (just to allow sharding later on)

    Args:
        var_data: DataArray to get the chunks from

    """
    if var_data.chunks:
        # get the maximal chunk shape for zarr encoding -> theoretically it wouldnt be necessary to take the max, as non-uniform chukning (1024, 806)
        # has irregular chunksizes trailing, but the syntax and goal of the code is much clearer this way
        max_chunksizes = [max(c) for c in var_data.chunks]

        if shard_along_smallest_dimension:
            band_dim = _band_like_dim_index(var_data)
            if band_dim is not None:
                max_chunksizes[band_dim] = 1

        return tuple(max_chunksizes)
    raise ValueError(
        f"Datavariable {var_data.name!r} is not chunked already, cannot derive Zarr encoding chunks -> will lead to unchunked array"
    )


def _forward_unpacked_encoding(
    var_name: Hashable, var_data: xr.DataArray, var_encoding: XarrayDataArrayEncoding
) -> XarrayDataArrayEncoding:
    """Update the source encoding of an unpacked variable, with an explicit Zarr fill value."""
    # Pin the Zarr fill_value rather than letting xarray versions infer different ones.
    fv = explicit_fill_value(var_data)
    if fv is not UNSET:
        var_encoding["fill_value"] = fv
    elif "fill_value" in var_data.attrs:
        # On Zarr v3 CPM products the EOPF `fill_value` attribute is the only nodata value.
        var_encoding["_FillValue"] = var_data.attrs["fill_value"]

    # Integer variables without CF packing (e.g. SCL) also need a CF `_FillValue`,
    # as packed variables have, since some clients require it. Only a declared
    # nodata value is used: the Zarr fill value (often 0) can be valid data, e.g.
    # for probabilities and bitmasks.
    if np.issubdtype(var_data.dtype, np.integer):
        nodata = var_encoding.get("_FillValue", encoding_utils.find_fill_value(var_data))
        if nodata is not None:
            var_encoding["_FillValue"] = int(nodata)
            var_encoding.setdefault("fill_value", int(nodata))
            # Keep it on the variable too: the attributes are sanitized afterwards,
            # and the coarser pyramid levels are built from this variable.
            var_data.encoding["_FillValue"] = int(nodata)

    for key in XARRAY_ENCODING_KEYS - {"compressors", "shards", "chunks", "fill_value"}:
        if key in var_data.encoding:
            var_encoding[key] = var_data.encoding[key]

    unknown = set(var_data.encoding) - XARRAY_ENCODING_KEYS
    if unknown:
        log.warning("Unknown encoding keys in %s: %s", var_name, unknown)

    return var_encoding


def build_dataarray_encoding(
    var: xr.DataArray,
    enable_sharding: bool = True,
    compression_level: int = 3,
    shard_along_smallest_dimension: bool = False,
) -> XarrayDataArrayEncoding:
    import math

    from zarr.codecs import BloscCodec

    _encoding: XarrayDataArrayEncoding = {}
    compressor = BloscCodec(cname="zstd", clevel=compression_level, shuffle="shuffle", blocksize=0)

    encoding_chunks = get_chunking_for_encoding(var, shard_along_smallest_dimension)

    _encoding["chunks"] = encoding_chunks
    _encoding["compressors"] = (compressor,)

    # check if the given array is small enough to fit into the given encoding chunk size
    # this ensures no single-chunk-array is unneccessarily sharded, resulting in reduced http requests
    array_fits_into_chunk = all(s <= c for s, c in zip(var.shape, encoding_chunks, strict=True))

    # --- Shards: cover the whole array, one shard per array -----------
    if enable_sharding and not array_fits_into_chunk:
        # select next largest mutliple of chunksize to fit full array
        shards_ = [
            math.ceil(shape / chunk) * chunk
            for shape, chunk in zip(var.shape, encoding_chunks, strict=True)
        ]
        if shard_along_smallest_dimension:
            band_dim = _band_like_dim_index(var)
            if band_dim is None:
                log.warning(
                    "shard_along_smallest_dimension=True but %s has no "
                    "recognized band-like dimension (%s); falling back to "
                    "whole-array sharding",
                    var.name,
                    list(var.dims),
                )
            else:
                shards_[band_dim] = encoding_chunks[band_dim]

        _encoding["shards"] = tuple(shards_)
    else:
        _encoding["shards"] = None

    return _encoding


def create_uniform_encoding(
    dataset: xr.Dataset,
    *,
    enable_sharding: bool = True,
    compression_level: int = 3,
    scale_offset_codec: bool = False,
    chunk_and_shard_coords: bool = False,
    shard_along_smallest_dimension: bool = False,
) -> dict[str, XarrayDataArrayEncoding]:
    """
    Create encoding (compression, chunking, sharding) for a dataset.

    Chunking is taken from the input dataset's existing chunks which HAS to be present, which has to be enforced before calling this fucntion.
    Tests inside this fucntion from `get_chunking_for-encoding` will raise a ValueError if no chunks are present. Sharding always covers the *entire* array along every
    dimension, sized as the smallest multiple of that dimension's chunk size
    that is >= the array's shape — so a shard always contains a whole number
    of chunks and there is exactly one shard per array. This avoids partial
    edge chunks ending up in their own oddly-sized shard when e.g. shape=1830
    and chunk=1024 (shard becomes 2048, i.e. 2 chunks, not some 1830-based
    value that would clip/overlap the second chunk).

    Packed variables (see `packing_of`) keep their source integer dtype on disk.
    By default they are written as in the ESA product: packed integers with CF
    `scale_factor`, `add_offset` and `_FillValue`, and they stay packed integers
    in `dataset` (no cast to float). With `scale_offset_codec`, they are
    replaced in `dataset` by their decoded float32 values, and the Zarr
    `scale_offset` + `cast_value` codecs pack them, with no CF scale
    attributes. Other variables keep their dtype and fill value.

    """
    encoding: dict[str, XarrayDataArrayEncoding] = {}

    for var_name in list(dataset.data_vars):
        packing = encoding_utils.packing_of(dataset[var_name])
        if packing is not None:
            dataset[var_name] = encoding_utils.normalize_packed(
                dataset[var_name], packing, scale_offset_codec=scale_offset_codec
            )
        else:
            dataset[var_name] = encoding_utils._drop_trivial_scaling(dataset[var_name])

        var_data = dataset[var_name]
        var_encoding = build_dataarray_encoding(
            var_data,
            enable_sharding=enable_sharding,
            compression_level=compression_level,
            shard_along_smallest_dimension=shard_along_smallest_dimension,
        )

        # `to_zarr(encoding=...)` replaces each variable's `.encoding`, so the
        # variables keep their packing for the pyramid levels while only the
        # keys below are written.
        if packing is not None and not scale_offset_codec:
            # The data are already the packed integers and the CF `scale_factor`
            # and `add_offset` are attributes, so xarray writes them unchanged.
            if packing.fill_value is not None:
                var_encoding["_FillValue"] = packing.fill_value
                var_encoding["fill_value"] = packing.fill_value
        elif packing is not None:
            var_encoding["filters"] = encoding_utils._scale_offset_filters(packing)
            var_encoding["fill_value"] = "NaN"
            # CF _FillValue attribute for xarray issue #11345.
            var_data.attrs["_FillValue"] = np.nan
        else:
            var_encoding = _forward_unpacked_encoding(var_name, var_data, var_encoding)
            # Sanitize source-only attributes (replace dict — ``.update`` cannot
            # remove keys, so stale ``_eopf_attrs`` / ``dtype`` / ``valid_*`` would
            # otherwise leak into the output).
            is_float = np.issubdtype(var_data.dtype, np.floating)
            var_data.attrs = sanitize_array_attrs(
                var_data.attrs, is_decoded_float=is_float, dtype=var_data.dtype
            )

        encoding[str(var_name)] = var_encoding

    for coord_name, coord_data in dataset.coords.items():
        # coord_encoding: XarrayDataArrayEncoding = {}

        if chunk_and_shard_coords:
            # skip indexed coords which are likely not chunked and non-arrays without a shape (namely spatial_ref)
            if coord_name in dataset.xindexes or not coord_data.shape:
                # apply compressor anyway, to guarantee an encoding is set, to avoid conflicts in auto-assigning a mismatched encoding with zarr v2
                coord_encoding: XarrayDataArrayEncoding = {"compressors": ()}
            else:
                coord_encoding = build_dataarray_encoding(
                    coord_data,
                    enable_sharding=enable_sharding,
                    compression_level=compression_level,
                    shard_along_smallest_dimension=shard_along_smallest_dimension,
                )
        else:
            coord_encoding: XarrayDataArrayEncoding = {"compressors": ()}

        coord_data.attrs = sanitize_array_attrs(coord_data.attrs, dtype=coord_data.dtype)
        encoding[str(coord_name)] = coord_encoding

    return encoding


@runtime_checkable
class CRSLike(Protocol):
    """A coordinate reference system that can serialize to EPSG/WKT2.

    Both ``pyproj.CRS`` and ``rasterio.crs.CRS`` satisfy this; the conversion
    code accepts either, so we depend on the shared interface rather than a
    concrete class.
    """

    def to_epsg(self) -> int | None: ...

    def to_wkt(self) -> str: ...


def proj_attrs_for_crs(crs: CRSLike | None) -> GeoProjAttrs:
    """Build the ``proj`` convention data keys for a CRS.

    Prefers an EPSG code (``proj:code``) and falls back to WKT2
    (``proj:wkt2``). Returns an empty mapping when *crs* is ``None`` or exposes
    no EPSG code.
    """
    if crs is None:
        return GeoProjAttrs()
    epsg = crs.to_epsg()
    if epsg:
        return GeoProjAttrs({"proj:code": f"EPSG:{epsg}"})
    return GeoProjAttrs({"proj:wkt2": crs.to_wkt()})


def build_convention_attrs(
    *,
    spatial: SpatialAttrs | None,
    crs: CRSLike | None,
    multiscales: MultiscalesAttrs | None = None,
) -> MultiConventionAttrs:
    """Build validated multiscales + ``spatial`` + ``proj`` convention attributes.

    Delegates to :func:`zarr_cm.create_many`, which validates each convention's
    data and emits the matching convention-metadata objects into a combined
    ``zarr_conventions`` array. The CMOs are ordered multiscales (if present),
    then spatial, then proj. *spatial* holds the ``spatial:*`` keys; the proj
    keys are derived from *crs* via :func:`proj_attrs_for_crs`.

    The proj convention is only included when *crs* yields a usable CRS
    representation; otherwise only the other conventions are emitted (a proj
    convention with no CRS field is invalid).
    """
    conventions: dict[zarr_cm.ConventionName, MultiscalesAttrs | SpatialAttrs | GeoProjAttrs] = {}
    if multiscales is not None:
        conventions["multiscales"] = multiscales

    if spatial is not None:
        conventions["spatial"] = spatial

    proj = proj_attrs_for_crs(crs)
    if proj:
        conventions["geo-proj"] = proj

    # create_many validates each convention and emits its CMO. It returns a
    # generic JSON dict; narrow to the combined convention TypedDict.
    result = zarr_cm.create_many(conventions)
    return cast("MultiConventionAttrs", result)


def _resolve_asset_keys(candidates: Mapping[str, str], taken: set[str]) -> dict[str, str]:
    """Map each href to a unique STAC asset key, independent of the order of `candidates`.

    `candidates` maps an array href to its base key. A base key used by a single href
    (and not in `taken`) is kept. Otherwise *all* hrefs sharing it are qualified with
    their closest parent groups, as few as needed to tell them apart, e.g.
    `elevation_angle_IW1_258175_antenna_pattern` and `elevation_angle_IW1_258175_gcp`.
    If the group paths cannot separate them, a counter is appended (sorted by href).
    `taken` are the keys already in use (e.g. assets of the input); they are never reused.
    """
    # aggregate the possible overlaps by key to group them for resolving duplicate keys
    by_key: dict[str, list[str]] = defaultdict(list)
    for href, key in candidates.items():
        by_key[key].append(href)

    used = set(taken)
    resolved: dict[str, str] = {}

    for key, hrefs in sorted(by_key.items()):
        hrefs = sorted(hrefs)

        # best case: key was not present in initial `assets` or is there are just no duplicates
        if len(hrefs) == 1 and key not in used:
            names = {hrefs[0]: key}

        # determine resolving asset key to exclude duplicate names
        else:
            # groups of each href, closest last; the array name itself is excluded
            parents = {h: h.strip("/").split("/")[:-1] for h in hrefs}
            for depth in range(1, max(len(p) for p in parents.values()) + 1):
                names = {h: "_".join([key, *p[-depth:]]) for h, p in parents.items()}
                if len(set(names.values())) == len(hrefs) and not set(names.values()) & used:
                    break

            # worst case: group paths alone don't separate them -> add a deterministic counter (sorted to remain reproducible between calls)
            else:
                names = {}
                counter = 0
                for h in hrefs:
                    counter += 1
                    while f"{key}_{counter}" in used:
                        counter += 1
                    names[h] = f"{key}_{counter}"
            log.info("Qualified duplicate STAC asset keys", base_key=key, assets=names)
        used.update(names.values())
        resolved.update(names)
    return resolved


def _dataset_variable_names(ds: object) -> tuple[str, ...] | None:
    """The data variable names of a `datasets` entry, or None if it holds no dataset.

    An entry is an `xr.Dataset` (the DataTree writers) or the names themselves
    (the plan-driven S2 writer, which has no Dataset in hand).
    """
    if isinstance(ds, xr.Dataset):
        return tuple(str(name) for name in ds.data_vars)
    if isinstance(ds, tuple | list) and all(isinstance(name, str) for name in ds):
        return tuple(ds)
    return None


def _drop_stale_assets(stac_attrs: dict[str, Any], datasets: Mapping[str, object]) -> None:
    """Remove the assets whose array is no longer at its href after the conversion.

    Only hrefs into a group the conversion wrote (a key of `datasets`) are checked: the
    asset is stale if that group is a parent without own arrays (`None`, e.g. OLCI
    `/measurements` once its bands are moved to `/measurements/r0`) or no longer holds
    the variable. Assets of groups not in `datasets`, URLs and placeholders (e.g.
    `"null"`) are kept.
    """
    groups = {path.strip("/"): ds for path, ds in datasets.items()}
    stale: dict[str, str] = {}
    for key, asset in stac_attrs.items():
        if not isinstance(asset, Mapping) or not _is_store_href(href := asset.get("href")):
            continue
        group, _, var_name = href.strip("/").rpartition("/")
        if group not in groups:
            continue
        ds = groups[group]
        held = ds.variables if isinstance(ds, xr.Dataset) else _dataset_variable_names(ds)
        if held is None or var_name not in held:
            stale[key] = href
    for key in stale:
        del stac_attrs[key]
    if stale:
        log.info("Removed STAC assets of arrays moved by the conversion", assets=stale)


def extend_stac_discovery_metadata(
    datasets: Mapping[str, object],
    dt_attributes: dict[Hashable, Any],
    product_type: SType | None,
    stac_asset_paths: list[str] | None = None,
) -> dict[Hashable, Any]:
    """Add a `stac_discovery` asset for every written array that no asset references yet.

    Covers the multiscale levels and the bands injected into native levels (e.g. b08
    in r20m/r60m), so every band can carry its STAC statistics. A new asset is keyed
    `<variable>_<group name>` (e.g. `b02_r120m`); a key already in use is not replaced.

    Covers the addition of missing assets (due to CPM not adding them), to S1 GRD and SLC.

    Assets of arrays the conversion moved (e.g. the S3 OLCI bands from `/measurements`
    to `/measurements/r0`) are removed with `_drop_stale_assets`, based on the provided `datasets` dictionary which cotnains touched groups (should include all).

    This means, non-existing assets are removed for ALL datasets BEFORE adding them back again, wheras the scanning and addition of missing assets is only applied for `stac_asset_paths` (namely `measurements` and any `multiscale` group). This behaviour does not change previous outputs and maintains the structure of previous commits.


    """
    if product_type is None:
        log.warning(
            "`product_type` is not determined, will fall back to base method of assigning asset_keys by <variable>_<group>."
        )

    stac_attrs = dt_attributes.get("stac_discovery", {}).get("assets")
    # no `assets` at all (e.g. test trees) -> nothing to extend; an empty `{}` (e.g. SLC) still gets filled
    if stac_attrs is None:
        return dt_attributes

    # assets of arrays that were moved by the conversion (e.g. OLCI `/measurements/<band>` -> `/measurements/r0/<band>`)
    # are dropped first so stale assets are removed and the moved arrays get new assets to maintain integrety of the store
    _drop_stale_assets(stac_attrs, datasets)

    existing_hrefs = {
        asset["href"].strip("/")
        for asset in stac_attrs.values()
        if isinstance(asset, Mapping) and _is_store_href(asset.get("href"))
    }

    # href -> base asset key; duplicate keys are resolved after the loop (`_resolve_asset_keys`)
    candidates: dict[str, str] = {}
    # sorted for a deterministic order: the groups of a tree opened from Zarr come in listing order
    for group_path, ds in sorted(datasets.items(), key=lambda item: item[0]):
        if ds is None:
            continue
        add_stac_assets = (
            any(stac_asset_path in group_path for stac_asset_path in stac_asset_paths)
            if stac_asset_paths
            else True
        )
        if add_stac_assets:
            var_names = _dataset_variable_names(ds)
            if var_names is None:
                log.warning("Found non-dataset object in datasets!", dataset=ds)
                continue
            for var_name in var_names:
                href = f"{group_path}/{var_name}"

                # skip if its spatial_ref, root, or already included
                if var_name == "spatial_ref" or href.strip("/") in existing_hrefs:
                    continue

                # catch uncaught SType -> provides warning earlier but wont break non-multiscale inclusion
                if product_type is None:
                    group = group_path.rsplit("/", 1)[
                        -1
                    ]  # one group above the variable is selected as the asset key
                    asset_key = f"{var_name}_{group}"

                # S2 specific catch
                elif product_type == SType.L2A or product_type == SType.L1C:
                    resolution = group_path.rsplit("/", 1)[-1]  # "r120m"
                    asset_key = f"{var_name}_{resolution}"

                # GRD specific catch
                elif product_type == SType.GRD:
                    asset_key = str(var_name)

                # SLC specific parsing
                elif product_type == SType.SLC:
                    # get and assign burst_id -> asset_key
                    # href = '/S01SIWSLC_20260731T234807_0014_C050_C079_0116E8_IW1_258173/conditions/antenna_pattern/swath'
                    # burst_id = 'IW1_258173'
                    burst_id = "_".join(href.split("/")[1].split("_")[-2:])
                    asset_key = f"{var_name}_{burst_id}"

                # S3 multiscale levels are named by their level -> `oa01_radiance_r0` or `lst_r0`
                elif product_type in {
                    SType.LFR,
                    SType.LRR,
                    SType.EFR,
                    SType.ERR,
                    SType.LST,
                    SType.RBT,
                }:
                    level = group_path.rsplit("/", 1)[-1]  # "r0", "r1", ...
                    asset_key = f"{var_name}_{level}"

                # catch-all for non-None `product_types` as all other ones are set. Remove once all products are added`covered and switch to generic assigning method
                else:
                    # not reached, but kept in place as sepcific tests catch that behaviour and a changing `SType` behaviour might make it relevant
                    raise ValueError(
                        "until now only `L2A`, `L1C`, `GRD`, `SLC`, `EFR`, `ERR`, `LFR`, `LRR`, `RBT` and `LST` are supported."
                    )

                candidates[href] = asset_key

    # resolve duplicate keys only once all are known, so the keys do not depend on the group order
    for href, asset_key in sorted(_resolve_asset_keys(candidates, set(stac_attrs)).items()):
        stac_attrs[asset_key] = {"href": href, "title": asset_key}

    return dt_attributes


class StacStatistics(TypedDict, total=False):
    """STAC Statistics Object (STAC 1.1 common metadata).

    Computed from the values as stored in the array, i.e. before a CF scale/offset
    (`raster:scale`/`raster:offset`) is applied, with the nodata value masked. For
    packed bands they are in counts, which is what clients that do not apply the
    scale/offset (e.g. ol-stac) need. With the Zarr scale-offset codecs the array
    itself returns decoded values, so the statistics are in physical units there.
    `count` is the number of valid (non-nodata) values the statistics are computed from.
    """

    minimum: float
    maximum: float
    mean: float
    stddev: float
    count: int
    valid_percent: float


def _is_store_href(href: object) -> TypeGuard[str]:
    """Whether a STAC asset href is a path inside the store (not a URL)."""
    return isinstance(href, str) and "://" not in href and bool(href.strip("/"))


def stac_asset_array_paths(attrs: Mapping[Hashable, Any]) -> set[str]:
    """Store paths (relative to the store root) referenced by the `stac_discovery` assets."""
    stac = attrs.get("stac_discovery")
    assets = stac.get("assets") if isinstance(stac, Mapping) else None
    if not isinstance(assets, Mapping):
        return set()
    return {
        asset["href"].strip("/")
        for asset in assets.values()
        if isinstance(asset, Mapping) and _is_store_href(asset.get("href"))
    }


def band_array_paths(
    output_path: str,
    array_paths: Iterable[str],
    storage_options: dict[str, Any] | None = None,
) -> set[str]:
    """The `array_paths` that hold band data, i.e. get STAC statistics.

    These are arrays in a `measurements` group (at any depth, e.g. S2 reflectance
    or S1 `<subroot>/measurements/grd`) and the levels of a multiscale pyramid
    (an array whose group's parent carries `multiscales`, e.g. `quality/atmosphere/r120m/aot`).
    Small metadata arrays (angles, footprints, calibration tables, ...) are left out.
    """
    if storage_options is None:
        storage_options = cast("dict[str, Any] | None", fs_utils.get_storage_options(output_path))
    root = zarr.open_group(output_path, mode="r", storage_options=storage_options)

    def is_pyramid(path: str) -> bool:
        group = root.get(path) if path else root
        return isinstance(group, zarr.Group) and "multiscales" in group.attrs

    selected = set()
    for path in array_paths:
        level_path = path.rpartition("/")[0]
        if "measurements" in level_path.split("/") or is_pyramid(level_path.rpartition("/")[0]):
            selected.add(path)
    return selected


def _has_statistics_dtype(var: xr.DataArray) -> bool:
    """Whether statistics can be computed for the values of `var` (real numbers, not bools)."""
    return np.issubdtype(var.dtype, np.integer) or np.issubdtype(var.dtype, np.floating)


def _lazy_statistics(var: xr.DataArray) -> dict[str, xr.DataArray]:
    """Lazy reductions of the stored values of `var` for a `StacStatistics`.

    `var` is opened without CF decoding. Its nodata value (see
    `encoding_utils.find_fill_value`) and NaN are masked out: the masked values are
    replaced by a neutral value of the array's own dtype (no float cast), and the mean
    and stddev are derived from the sums and the number of valid values. Only the
    squares are taken in float64, because they overflow the stored integer dtype.
    """
    valid = var.notnull()
    fill_value = encoding_utils.find_fill_value(var)
    if fill_value is not None and not np.isnan(fill_value):
        valid &= var != fill_value
    limits = np.iinfo(var.dtype) if np.issubdtype(var.dtype, np.integer) else np.finfo(var.dtype)
    zeroed = var.where(valid, 0)
    return {
        "minimum": var.where(valid, limits.max).min(),
        "maximum": var.where(valid, limits.min).max(),
        "count": valid.sum(),
        "sum": zeroed.sum(dtype="float64"),
        "sum_of_squares": (zeroed.astype("float64") ** 2).sum(),
    }


def _statistics_object(values: Mapping[str, Any], size: int) -> StacStatistics:
    """Statistics Object from computed reductions.

    Without valid values only `count` and `valid_percent` are given; non-finite
    values (e.g. infinities in float data) are left out.
    """
    statistics: StacStatistics = {}
    count = int(values["count"])
    if count:
        mean = float(values["sum"]) / count
        variance = max(float(values["sum_of_squares"]) / count - mean**2, 0.0)
        candidates = {
            "minimum": np.asarray(values["minimum"]).item(),
            "maximum": np.asarray(values["maximum"]).item(),
            "mean": mean,
            "stddev": variance**0.5,
        }
        for key, value in candidates.items():
            if np.isfinite(value):
                statistics[key] = value
    statistics["count"] = count
    if size:
        statistics["valid_percent"] = 100.0 * count / size
    return statistics


def compute_array_statistics(
    output_path: str,
    array_paths: Iterable[str],
    storage_options: dict[str, Any] | None = None,
) -> dict[str, StacStatistics]:
    """Statistics of the numeric arrays at `array_paths` (relative to the store root).

    Paths that are not arrays (e.g. groups) or hold non-numeric values are left out.
    All arrays are reduced in one dask computation, so each chunk is read once.
    """
    from dask.base import compute

    if storage_options is None:
        storage_options = cast("dict[str, Any] | None", fs_utils.get_storage_options(output_path))

    root = zarr.open_group(output_path, mode="r", storage_options=storage_options)
    names_by_group: dict[str, list[str]] = {}
    for path in sorted(set(array_paths)):
        if isinstance(root.get(path), zarr.Array):
            group, _, name = path.rpartition("/")
            names_by_group.setdefault(group, []).append(name)

    lazy: dict[str, dict[str, xr.DataArray]] = {}
    sizes: dict[str, int] = {}
    for group, names in names_by_group.items():
        dataset = xr.open_dataset(
            output_path,
            engine="zarr",
            group=group or None,
            chunks={},
            consolidated=False,
            mask_and_scale=False,
            decode_times=False,
            decode_timedelta=False,
            storage_options=storage_options,
        )
        for name in names:
            var = dataset.variables.get(name)
            if var is None or not _has_statistics_dtype(dataset[name]):
                continue
            path = f"{group}/{name}" if group else name
            lazy[path] = _lazy_statistics(dataset[name])
            sizes[path] = dataset[name].size

    (computed,) = compute(lazy)
    log.info("Computed array statistics", arrays=len(computed))
    return {path: _statistics_object(values, sizes[path]) for path, values in computed.items()}


def with_stac_asset_statistics(
    attrs: Mapping[Hashable, Any], statistics: Mapping[str, StacStatistics]
) -> dict[Hashable, Any]:
    """Return a copy of `attrs` with `statistics` added to each `stac_discovery` asset it covers.

    Each asset references a single array, so the statistics go on the asset itself
    rather than into a one-element `bands` array (STAC 1.1 common metadata).
    """
    import copy

    attrs = copy.deepcopy(dict(attrs))
    stac = attrs.get("stac_discovery")
    assets = stac.get("assets") if isinstance(stac, Mapping) else None
    if not isinstance(assets, Mapping):
        return attrs
    for asset in assets.values():
        if not isinstance(asset, dict) or not _is_store_href(asset.get("href")):
            continue
        path = asset["href"].strip("/")
        if path in statistics:
            asset["statistics"] = dict(statistics[path])
    return attrs


def explicit_fill_value(var: xr.DataArray) -> Any:
    """Pick a zarr-level `fill_value` for `var` based on its source `_FillValue`.

    Different xarray versions infer different on-disk fill values when the
    encoding dict doesn't pin it: older xarray defaults floats to 0.0; newer
    xarray honours the source `_FillValue`. Setting `fill_value` explicitly
    via this helper removes that degree of freedom so the on-disk metadata is
    stable across xarray versions.

    Returns
    -------
    object
        The value to assign to `encoding["fill_value"]`. The sentinel `UNSET`
        is returned when the source has no `_FillValue` (caller should leave
        the encoding entry alone). For non-finite floats, returns the
        JSON-canonical string form (`"NaN"` / `"Infinity"` / `"-Infinity"`)
        that zarr-python serialises.
    """
    source_fill = var.encoding.get("_FillValue")
    if source_fill is None:
        return UNSET
    fill_arr = np.asarray(source_fill)
    if np.issubdtype(fill_arr.dtype, np.floating) and not np.isfinite(fill_arr):
        if np.isnan(fill_arr):
            return "NaN"
        return "Infinity" if fill_arr > 0 else "-Infinity"
    return source_fill


def normalize_cf_array_attrs(
    attrs: Mapping[str, Any], dtype: np.dtype[Any] | None = None
) -> dict[str, Any]:
    """Return a copy of *attrs* with the CF attributes put right
    (EOPF-Explorer/data-model#351).

    - A ``flag_meanings`` list is joined into the one blank-separated string
      CF defines.
    - The ``dtype`` attribute, which repeats the array's data type, is removed,
      except on a boolean *dtype*: there xarray reads it as the data type to
      write, and without it stores the array as int8.
    - ``valid_min`` / ``valid_max`` outside the range of an integer *dtype*
      (``valid_max: 65535`` on a ``uint8`` array, say) are removed: they
      cannot describe the stored values.
    """
    out = dict(attrs)
    if dtype is None or np.dtype(dtype) != np.bool_:
        out.pop("dtype", None)
    meanings = out.get("flag_meanings")
    if isinstance(meanings, (list, tuple)):
        out["flag_meanings"] = " ".join(str(meaning) for meaning in meanings)
    if dtype is not None and np.dtype(dtype).kind in "iu":
        info = np.iinfo(dtype)
        for key in ("valid_min", "valid_max"):
            value = out.get(key)
            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and not info.min <= value <= info.max
            ):
                del out[key]
    return out


def sanitize_array_attrs(
    attrs: dict[str, Any],
    *,
    is_decoded_float: bool = False,
    dtype: np.dtype[Any] | None = None,
) -> dict[str, Any]:
    """Return a copy of *attrs* with source-only and misleading keys removed.

    - ``_eopf_attrs`` and ``_FillValue`` are always removed. ``_FillValue``
      belongs in the variable's *encoding* (where the zarr-level fill value is
      carried), not in its attributes; callers that need a CF ``_FillValue``
      attribute (e.g. the NaN workaround for xarray issue #11345) must re-add
      it after sanitizing.
    - The CF attributes are put right (`normalize_cf_array_attrs`): a
      ``flag_meanings`` list is joined, ``dtype`` is removed (kept on a
      boolean *dtype*, so pass it), and ``valid_min`` / ``valid_max`` outside
      the range of *dtype* are removed.
    - For float measurement arrays (*is_decoded_float=True*), also removes
      the raw-encoding leftover ``fill_value`` and rewrites
      ``units: "digital_counts"`` → ``"1"``. ``valid_min`` / ``valid_max``
      are kept, unless out of the range of an integer *dtype* (above):
      callers pass the flag for native floats, whose range is in physical
      units, and for re-packed integers and integers decoded only for their
      CF fill, whose range is in stored units; the decode path that unpacks integers drops them itself
      (``encoding_utils``).

    - Geo-proj *convention* keys (``proj:code``, ``proj:wkt2``,
      ``proj:projjson``) are always removed: per the minispec they belong on
      (or are inherited from) the enclosing group, and source products carry
      them on arrays without the required ``zarr_conventions`` declaration.
      Legacy external keys such as ``proj:epsg`` are left alone.

    CF keys ``scale_factor`` and ``add_offset`` are always preserved.
    """
    dropped = {"_eopf_attrs", "_FillValue", *geo_proj_cm.CONVENTION_KEYS}
    out = normalize_cf_array_attrs({k: v for k, v in attrs.items() if k not in dropped}, dtype)

    if is_decoded_float:
        out.pop("fill_value", None)
        if out.get("units") == "digital_counts":
            out["units"] = "1"
    return out


def downsample_2d_array(
    source_data: np.ndarray,
    target_height: int,
    target_width: int,
    nodata_value: float | None = None,
) -> np.ndarray:
    """
    Downsample a 2D array using block averaging with proper nodata handling.

    Parameters
    ----------
    source_data : numpy.ndarray
        Source 2D array
    target_height : int
        Target height
    target_width : int
        Target width
    nodata_value : float, optional
        Value representing nodata/fill areas. If provided, these areas will be
        excluded from averaging and preserved in the output.

    Returns
    -------
    numpy.ndarray
        Downsampled 2D array with nodata values preserved
    """
    source_height, source_width = source_data.shape

    # Calculate block sizes
    block_size_y = source_height // target_height
    block_size_x = source_width // target_width

    if block_size_y > 1 and block_size_x > 1:
        # Block averaging with nodata handling
        reshaped = source_data[: target_height * block_size_y, : target_width * block_size_x]
        reshaped = reshaped.reshape(target_height, block_size_y, target_width, block_size_x)

        if nodata_value is not None and not np.isnan(nodata_value):
            # Create mask for valid data (not nodata)
            valid_mask = reshaped != nodata_value

            # Calculate mean only for valid data
            with np.errstate(invalid="ignore", divide="ignore"):
                # Sum valid values and count valid pixels
                valid_sum = np.where(valid_mask, reshaped, 0).sum(axis=(1, 3))
                valid_count = valid_mask.sum(axis=(1, 3))

                # Calculate mean, preserving nodata where no valid data exists
                downsampled = np.where(valid_count > 0, valid_sum / valid_count, nodata_value)
        elif nodata_value is not None and np.isnan(nodata_value):
            # Handle NaN nodata values
            with np.errstate(invalid="ignore"):
                downsampled = np.nanmean(reshaped, axis=(1, 3))
        else:
            # No nodata handling needed
            downsampled = reshaped.mean(axis=(1, 3))
    else:
        # Simple subsampling
        y_indices = np.linspace(0, source_height - 1, target_height, dtype=int)
        x_indices = np.linspace(0, source_width - 1, target_width, dtype=int)
        downsampled = source_data[np.ix_(y_indices, x_indices)]

    return downsampled


def is_grid_mapping_variable(ds: xr.Dataset, var_name: str) -> bool:
    """
    Check if a variable is a grid_mapping variable by looking for references to it.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset to check
    var_name : str
        Variable name to check

    Returns
    -------
    bool
        True if this variable is referenced as a grid_mapping
    """
    for data_var in ds.data_vars:
        if (
            data_var != var_name
            and "grid_mapping" in ds[data_var].attrs
            and ds[data_var].attrs["grid_mapping"] == var_name
        ):
            return True
    return False


def calculate_aligned_chunk_size(dimension_size: int, target_chunk_size: int) -> int:
    """
    Calculate a chunk size that divides evenly into the dimension size.

    This ensures that Zarr chunks align properly with the data dimensions,
    preventing chunk overlap issues when writing with Dask.

    Parameters
    ----------
    dimension_size : int
        Size of the dimension to chunk
    target_chunk_size : int
        Desired chunk size

    Returns
    -------
    int
        Aligned chunk size that divides evenly into dimension_size
    """
    if target_chunk_size >= dimension_size:
        return dimension_size

    # Find the largest divisor of dimension_size that is <= target_chunk_size
    for chunk_size in range(target_chunk_size, int(target_chunk_size * 0.51), -1):
        if dimension_size % chunk_size == 0:
            return chunk_size

    # If no divisor is found, return the closest value to target_chunk_size
    return min(target_chunk_size, dimension_size)


def validate_existing_band_data(
    existing_group: xr.Dataset, var_name: str, reference_ds: xr.Dataset
) -> bool:
    """
    Validate that a specific band exists and is complete in the dataset.

    Parameters
    ----------
    existing_group : xarray.Dataset
        Existing dataset to validate
    var_name : str
        Name of the variable to validate
    reference_ds : xarray.Dataset
        Reference dataset structure for comparison

    Returns
    -------
    bool
        True if the variable exists and is valid, False otherwise
    """
    try:
        # Check if the variable exists
        if var_name not in existing_group.data_vars and var_name not in existing_group.coords:
            return False

        # Check shape matches
        if var_name in reference_ds.data_vars:
            expected_shape = reference_ds[var_name].shape
            existing_shape = existing_group[var_name].shape

            if expected_shape != existing_shape:
                return False

        # Check required attributes for data variables
        if var_name in reference_ds.data_vars and not is_grid_mapping_variable(
            reference_ds, var_name
        ):
            required_attrs = ["_ARRAY_DIMENSIONS", "standard_name"]
            for attr in required_attrs:
                if attr not in existing_group[var_name].attrs:
                    return False

        # Check rio CRS
        if existing_group.rio.crs != reference_ds.rio.crs:
            return False

        # Basic data integrity check for data variables
        if var_name in existing_group.data_vars and not is_grid_mapping_variable(
            existing_group, var_name
        ):
            try:
                # Just check if we can access the array metadata without reading data
                array_info = existing_group[var_name]
                if array_info.size == 0:
                    return False
                # read a piece of data to ensure it's valid
                test = array_info.isel(dict.fromkeys(array_info.dims, 0)).values.mean()
                if np.isnan(test):
                    return False
            except Exception as e:
                log.info("Error validating variable", var_name=var_name, error=str(e))
                return False

    except Exception:
        return False
    else:
        return True


def compute_overview_gcps(
    ds_gcp: xr.Dataset, scale_factor: float, width: int, height: int
) -> xr.Dataset:
    """Compute new GCPs for a given overview from the original GCPs.

    Parameters
    ----------
    ds_gcp : xr.Dataset
        the original GCPs
    scale_factor : float
        Overview's scale factor
    width : int
        Overview's width
    height : int
        Overview's height

    Returns
    -------
    ds_gcp_overview : xr.Dataset
        A new dataset where GCPs line and pixel coordinates are updated
        for the overview, and where duplicate line/pixel GCPs are
        merged together by averaging their latitude, longitude and height.

    """
    return (
        # compute the new decimated line/pixel coordinates
        # TODO: trim line values with height and pixel values with width?
        ds_gcp.assign_coords(
            line=np.round(ds_gcp.line / scale_factor).astype(np.int64),
            pixel=np.round(ds_gcp.pixel / scale_factor).astype(np.int64),
        )
        # find duplicate line/pixel GCPs
        # and compute average for latitude, longitude and height
        .pipe(lambda ds: ds.groupby(["line", "pixel"]))
        .mean()
        # re-assign original dimensions
        .rename_dims(line="azimuth_time", pixel="ground_range")
    )


def write_store_geo_metadata(
    output_path: str,
    input_root_attrs: dict[str, dict[str, Any]] | None = None,
    storage_options: dict[str, Any] | None = None,
) -> None:
    """Write the minispec store-root metadata on the root group.

    Walks the zarr store, collects every child-group `spatial:bbox` along with
    its CRS (resolved from ``proj:code`` / ``proj:wkt2`` / ``proj:projjson``),
    reprojects each to EPSG:4326 with edge densification and writes the union
    plus the CRS code and the matching ``zarr_conventions`` declaration on the
    root group. Groups whose CRS cannot be resolved are skipped with a warning
    rather than assumed to be in degrees. The CRS is always declared explicitly
    per the Store Root section of the minispec — there is no implicit default.

    When *storage_options* is ``None``, the store's options are derived from
    *output_path* via :func:`eopf_geozarr.conversion.fs_utils.get_storage_options`
    so remote (e.g. S3) stores honour the configured endpoint and credentials.
    """
    from pyproj import Transformer

    from eopf_geozarr.conversion import fs_utils

    if storage_options is None:
        storage_options = cast("dict[str, Any] | None", fs_utils.get_storage_options(output_path))

    root = zarr.open_group(output_path, mode="r+", storage_options=storage_options)

    bboxes_4326: list[Bbox] = []

    def _collect_bbox_4326(group: zarr.Group, attrs: Mapping[str, Any], corners: Bbox) -> None:
        """Append the group's bbox in EPSG:4326, or log why it is skipped."""
        if not _has_proj_crs(attrs):
            log.warning(
                "Group has spatial:bbox but no proj:* CRS; skipping it for the store-root footprint",
                group=group.path,
            )
            return
        try:
            crs = _crs_from_attrs(attrs)
        except CRSError as e:  # malformed stored metadata
            log.warning(
                "Unresolvable proj:* CRS; skipping group bbox", group=group.path, error=str(e)
            )
            return
        if crs.to_epsg() == 4326:
            bboxes_4326.append(corners)
            return
        try:
            transformer = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
            # transform_bounds densifies the edges, which corner-wise
            # transformation misses (projected edges curve in lon/lat).
            bboxes_4326.append(transformer.transform_bounds(*corners, densify_pts=21))
        except Exception as e:  # never abort the write for one group
            log.warning(
                "Failed to reproject group bbox; skipping it", group=group.path, error=str(e)
            )

    def _walk(group: zarr.Group) -> None:
        attrs = dict(group.attrs)
        bbox = attrs.get("spatial:bbox")
        if _is_bbox(bbox):
            _collect_bbox_4326(group, attrs, _as_bbox(bbox))
        for child in group.groups():
            _walk(child[1])

    for _, child_group in root.groups():
        _walk(child_group)

    if input_root_attrs and not bboxes_4326:
        log.warning(
            "deriving bounding box for minimal spatial geozarr spec from stac metadata geometry -> more stable than bbox attribute"
        )
        try:
            stac_attrs = input_root_attrs.get("stac_discovery")

            if stac_attrs is None or not isinstance(stac_attrs, dict):
                log.warning("No usable stac_discovery block found; skipping store-root metadata")
            elif "geometry" not in stac_attrs:
                log.warning(
                    "stac_discovery present but no geometry found; skipping store-root metadata"
                )
            else:

                def _positions(c: Any) -> Any:
                    # flatten nested GeoJSON coordinates down to [x, y] positions
                    if isinstance(c[0], (int, float)):
                        yield c
                    else:
                        for sub in c:
                            yield from _positions(sub)

                pts = list(_positions(stac_attrs["geometry"]["coordinates"]))
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                bboxes_4326.append((min(xs), min(ys), max(xs), max(ys)))
        except KeyError:
            log.warning("No stac_discovery block found at all; skipping store-root metadata")
            return

    if not bboxes_4326:
        log.warning(
            "No spatial:bbox found anywhere in the store; skipping store-root spatial metadata"
        )
        return

    if any(b[0] > b[2] for b in bboxes_4326):
        # At least one footprint crosses the antimeridian; a single
        # [xmin, ymin, xmax, ymax] box cannot represent the union faithfully,
        # so fall back to the full longitude range.
        log.warning(
            "A child bbox crosses the antimeridian; store-root bbox uses the full longitude range"
        )
        xmin, xmax = -180.0, 180.0
    else:
        xmin = min(b[0] for b in bboxes_4326)
        xmax = max(b[2] for b in bboxes_4326)
    ymin = min(b[1] for b in bboxes_4326)
    ymax = max(b[3] for b in bboxes_4326)

    root_attrs: dict[str, Any] = {
        "zarr_conventions": [dict(spatial_cm.CMO), dict(geo_proj_cm.CMO)],
        "spatial:bbox": [xmin, ymin, xmax, ymax],
        "proj:code": "EPSG:4326",
    }
    root.attrs.update(root_attrs)
    log.info("Wrote store-root spatial metadata", bbox=[xmin, ymin, xmax, ymax])


def write_store_stac_metadata(
    output_path: str,
    input_root_attrs: dict[str, dict[str, Any]],
    storage_options: dict[str, Any] | None = None,
    overwrite_root_attrs: bool = False,
) -> None:
    """
    Adds root metadata passed in root_attrs to the new zarr store. This usually includes the stac metadata sstore in the root of the input zarr store.
    Also check if metadta is already present in root -> ioverruled and overwritten by specifing rhe overwrite_root_attrs=True
    """
    from eopf_geozarr.conversion import fs_utils

    if storage_options is None:
        storage_options = cast("dict[str, Any] | None", fs_utils.get_storage_options(output_path))

    root = zarr.open_group(output_path, mode="r+", storage_options=storage_options)

    # prevent the overwriting of attributes in the root node if they are present in the stac metadata.. this is a failsafe for future changes of cpm if the y include zarr metadata
    if not overwrite_root_attrs:
        original_attrs = set(dict(root.attrs).keys())
        new_attrs = set(input_root_attrs.keys())
        for int_attr in original_attrs.intersection(new_attrs):
            input_root_attrs.pop(int_attr)

    root.attrs.update(input_root_attrs)
    log.info(
        "Updated root metadata attributes for STAC ingestion",
        root_attrs=list(input_root_attrs.keys()),
    )

    # use the merged root attrs, since `stac_discovery` may have been popped from `input_root_attrs` above
    write_store_geozarr_version_metadata(
        output_path, input_root_attrs=dict(root.attrs), storage_options=storage_options
    )


def write_store_geozarr_version_metadata(
    output_path: str,
    input_root_attrs: Mapping[str, Any],
    storage_options: dict[str, Any] | None = None,
) -> None:
    """Adds the current git tag to the processing history of stac_discovery."""
    import copy

    from eopf_geozarr.conversion import fs_utils

    def git_version() -> str | None:
        from pathlib import Path

        try:
            import pygit2
        except ImportError:
            return None

        try:
            repo_path = pygit2.discover_repository(str(Path(__file__).resolve().parent))
            if repo_path is None:
                return None
            repo = pygit2.Repository(repo_path)
            return repo.describe(
                describe_strategy=pygit2.enums.DescribeStrategy.TAGS,
                show_commit_oid_as_fallback=True,
                always_use_long_format=True,
                dirty_suffix="-dirty",
            )
        except (LookupError, pygit2.GitError):
            return None

    if storage_options is None:
        storage_options = cast("dict[str, Any] | None", fs_utils.get_storage_options(output_path))

    root = zarr.open_group(output_path, mode="r+", storage_options=storage_options)

    stac = input_root_attrs.get("stac_discovery")
    if stac is None:
        log.info(
            "Could not find `stac_discovery` in passed down attributes, not applying geozarr verisoning."
        )
        return

    def package_version() -> str | None:
        from importlib.metadata import PackageNotFoundError, version

        try:
            return version("eopf-geozarr")
        except PackageNotFoundError:
            return None

    # fall back to the installed package version if there is no git history (e.g. installed from a wheel)
    eopf_geozarr_version = git_version() or package_version()
    if not eopf_geozarr_version:
        raise ValueError(
            "Could not derive EOPF_GEOZARR version from git version history or the installed package."
        )

    stac = copy.deepcopy(stac)
    software = stac.setdefault("properties", {}).setdefault("processing:software", {})
    software["EOPF_GEOZARR"] = eopf_geozarr_version

    root.attrs["stac_discovery"] = stac

    return
