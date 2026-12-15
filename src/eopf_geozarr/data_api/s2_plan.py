"""
Spec-level planning of the Sentinel-2 GeoZarr hierarchy.

This module is the metadata plane of the Sentinel-2 conversion:
`load_sentinel2` reads a Zarr store into the validated `Sentinel2Root` input
model — keeping the model as the carrier of everything the conversion needs,
instead of validating and discarding it — and `plan_geozarr` is a pure
function from that model to the GeoZarr hierarchy we want to write, as a
`Sentinel2GeoZarr` (a Zarr V3 `GroupSpec` tree whose member types name the
parts of the output that are fixed: the root, the reflectance pyramid and its
levels, and the levels of the auxiliary pyramids). No chunk data is read or
written here: realizing
the plan (copying and coarsening chunks into the planned arrays) is a
separate, data-plane step.

Everything the plan emits is derived from the input model's own metadata:
EOPF products carry `long_name` and the CF packing attributes on every band,
and the tile's georeferencing in `stac_discovery`, so the output documents
(band arrays retyped and laid out by the `WritePolicy`, per-level coordinate
arrays, the spatial/proj convention attributes, and the multiscales layout)
are all computable from the input document and the policy alone.

The reflectance pyramid follows the converter's policy
(`eopf_geozarr.s2_optimization`): the scale levels are
``(10, 20, 60, 120, 360, 720)`` metres, levels present in the input are
reused, coarser levels are derived from the level before them, and finer
bands are injected into the coarser native levels (`b08` everywhere; for L1C
also the other 10 m and 20 m bands) so they propagate through the overview
chain. The `conditions` and `quality` subtrees are carried: their own
multiscale groups (the classification masks and the cloud probabilities) are
planned by `AUX_MULTISCALE_LEVELS`, georeferenced datasets get their spatial
attributes, and the quicklook groups and scalar arrays are dropped, as the
converter drops them. The `proj` and `spatial` conventions are the only
georeferencing: no CF `grid_mapping` attribute or `spatial_ref` grid-mapping
array is written (EOPF-Explorer/data-model#352).
"""

from __future__ import annotations

import base64
import re
import struct
from collections.abc import Callable, Mapping
from math import ceil
from typing import TYPE_CHECKING, Annotated, Any, Final, Literal, NotRequired, Required

import numpy as np
import structlog
import xarray as xr
from pydantic import BaseModel, ConfigDict, Field
from pydantic_zarr.v3 import GroupSpec as GroupSpecV3
from pydantic_zarr.v3 import dtype_default_fill_value, is_array_spec, is_group_spec, parse_dtype_v3
from typing_extensions import TypedDict
from xarray.backends.zarr import FillValueCoder
from zarr.core.dtype import get_data_type_from_json
from zarr_cm import ConventionMetadataObject
from zarr_cm.multiscales import CMO as MULTISCALES_CMO
from zarr_cm.proj import CMO as PROJ_CMO
from zarr_cm.spatial import CMO as SPATIAL_CMO

from eopf_geozarr.conversion.utils import normalize_cf_array_attrs, sanitize_array_attrs
from eopf_geozarr.data_api.datatree import group_spec_from_datatree
from eopf_geozarr.data_api.geozarr.scope import GEOZARR_SCOPE
from eopf_geozarr.data_api.geozarr.v3 import DataArray
from eopf_geozarr.data_api.s2 import (
    BandMaskMembers,
    Sentinel2ConditionsGroup,
    Sentinel2ConditionsMaskGroup,
    Sentinel2MeteorologyGroup,
    Sentinel2QualityGroup,
    Sentinel2ResolutionDataset,
    Sentinel2Root,
)
from eopf_geozarr.s2_optimization.s2_multiscale import SCL_ATTRS, SCL_NODATA
from eopf_geozarr.zarr_io import read_documents

if TYPE_CHECKING:
    import zarr
    from pydantic_zarr.v3 import AnyArraySpec, AnyGroupSpec, FillValue
    from zarr_metadata.v3.chunk_grid.regular import RegularChunkGridObject
    from zarr_metadata.v3.codec.blosc import BloscCodecObject
    from zarr_metadata.v3.codec.bytes import BytesCodecObject
    from zarr_metadata.v3.codec.cast_value import CastValueCodecObject
    from zarr_metadata.v3.codec.scale_offset import ScaleOffsetCodecObject

log = structlog.get_logger()

S2Level = Literal["L1C", "L2A"]

#: Reflectance pyramid levels in metres, finest first (the converter's policy).
REFLECTANCE_SCALE_LEVELS: tuple[int, ...] = (10, 20, 60, 120, 360, 720)

#: Bands injected into coarser *native* levels, per product level, keyed by
#: target resolution in metres; generated levels inherit the previous level's
#: bands. Mirrors the converter's `inject_missing_bands` calls.
INJECTED_BANDS: dict[S2Level, dict[int, frozenset[str]]] = {
    "L2A": {20: frozenset({"b08"}), 60: frozenset({"b08"})},
    "L1C": {
        20: frozenset({"b02", "b03", "b04", "b08"}),
        60: frozenset({"b02", "b03", "b04", "b08", "b05", "b06", "b07", "b8a", "b11", "b12"}),
    },
}


class WritePolicy(BaseModel):
    """
    How the planned data arrays are chunked, sharded, compressed and packed.

    The defaults are 1024-pixel chunks, sharded, blosc-zstd level 3, and the
    ESA packed-integer layout. Coordinate arrays do not depend on the policy.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: The chunk edge length along every dimension of a data array (the
    #: whole dimension when it is shorter).
    spatial_chunk: Annotated[int, Field(gt=0)] = 1024
    #: Whether each data array is one shard of `spatial_chunk` chunks, or a
    #: plain grid of `spatial_chunk` chunks. An array that fits in one chunk
    #: is never sharded, as in the converter.
    enable_sharding: bool = True
    #: The blosc-zstd compression level of the data arrays.
    compression_level: Annotated[int, Field(ge=0, le=9)] = 3
    #: Whether the CF-packed arrays (the reflectance bands, and carried ones
    #: such as `aot` and `wvp`) are stored as decoded float32 values that the
    #: Zarr `scale_offset` and `cast_value` codecs pack, in place of the ESA
    #: packed integers with CF scale attributes.
    scale_offset_codec: bool = False


#: The policy `plan_geozarr` uses when none is given.
DEFAULT_WRITE_POLICY: Final = WritePolicy()

#: The CF attributes that describe a packed band, which the `scale_offset`
#: codec replaces.
_CF_PACKING_ATTRS = ("add_offset", "scale_factor", "valid_max", "valid_min")

#: Band attributes carried from the input document, in the order they are
#: carried; everything else (the EOPF bookkeeping such as `_eopf_attrs`,
#: `dtype` and `fill_value`, and the per-band `proj:wkt2`, which the
#: enclosing group's `proj:code` replaces) is dropped.
_BAND_ATTR_CARRY = (
    "add_offset",
    "long_name",
    "proj:bbox",
    "proj:epsg",
    "proj:shape",
    "proj:transform",
    "scale_factor",
    "short_name",
    "valid_max",
    "valid_min",
)

# base64 of a little-endian float64 NaN: the `_FillValue` spelling xarray
# stores for the float coordinate arrays
_NAN_FLOAT64_B64 = base64.b64encode(struct.pack("<d", float("nan"))).decode()

#: The little-endian `bytes` codec, the array -> bytes codec of every planned array.
_BYTES_LITTLE: Final[BytesCodecObject] = {"name": "bytes", "configuration": {"endian": "little"}}


def load_sentinel2(source: zarr.Group | xr.DataTree) -> Sentinel2Root:
    """
    Read a Zarr group or an xarray DataTree into the validated
    `Sentinel2Root` input model.

    The model is the carrier for the conversion: it holds exactly the members
    and attributes the GeoZarr plan reads, validated (member structure by the
    closed TypedDicts, attributes by the attribute models). A DataTree is
    read through its GroupSpec-shaped view (`group_spec_from_datatree`), so a
    tree built in memory validates like the Zarr V3 store xarray would write
    it. Raises `ValueError` (a `pydantic.ValidationError` for a Zarr V3
    source) when the source is not a Sentinel-2 product.

    The plan reads the model as the converter holds a product opened with CF
    decoding (`mask_and_scale=True`, as the Sentinel-2 CLI opens it): a raw
    tree's view is the same as a decoded one's, so a conversion of a raw tree
    can differ from the plan in the attributes and fills of arrays that
    declare a CF `_FillValue`.
    """
    if isinstance(source, xr.DataTree):
        # from_attributes: validate the plain spec's fields as the typed model's
        return Sentinel2Root.model_validate(group_spec_from_datatree(source), from_attributes=True)
    return Sentinel2Root.from_stored_metadata_json(read_documents(source))


def product_level(root: Sentinel2Root) -> S2Level:
    """
    The product level (L1C or L2A) of a Sentinel-2 product, read from the
    `stac_discovery` root attribute (the STAC id and `product:type` both
    carry it). Raises `ValueError` when neither names a known level.
    """
    stac = root.attributes.stac_discovery
    candidates: list[object] = [stac.get("id")]
    properties = stac.get("properties")
    if isinstance(properties, dict):
        candidates.append(properties.get("product:type"))
    for candidate in candidates:
        if not isinstance(candidate, str):
            continue
        for level in ("L2A", "L1C"):
            # "MSIL2A" in product ids; "S2MSI2A" in product:type
            if level in candidate or candidate.endswith(level[1:]):
                return level
    msg = "Could not determine the Sentinel-2 product level (L1C or L2A) from stac_discovery"
    raise ValueError(msg)


def _product_proj(root: Sentinel2Root) -> tuple[tuple[float, float], int] | None:
    """
    The product-level georeferencing, as (origin, EPSG), from the `proj:*`
    keys of `stac_discovery` `properties` — the only place the Zarr V3
    baselines (N0512) declare it. The origin is the bbox's (min-x, max-y)
    corner. Returns None when either is missing or malformed.
    """
    properties = root.attributes.stac_discovery.get("properties")
    if not isinstance(properties, dict):
        return None
    bbox = properties.get("proj:bbox")
    code = properties.get("proj:code")
    if (
        not isinstance(bbox, (list, tuple))
        or len(bbox) < 4
        or not all(isinstance(value, (int, float)) for value in bbox[:4])
        or not isinstance(code, str)
        or not code.startswith("EPSG:")
    ):
        return None
    return (float(bbox[0]), float(bbox[3])), int(code.removeprefix("EPSG:"))


def _shard_and_inner(
    shape: tuple[int, ...], spatial_chunk: int
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """
    The (shard, inner chunk) shapes for a data array: inner chunks of
    `spatial_chunk` per side (the whole dimension when smaller), shards
    rounded up to whole inner chunks.
    """
    inner = tuple(min(dim, spatial_chunk) for dim in shape)
    shard = tuple(
        dim if dim <= i else ceil(dim / i) * i for dim, i in zip(shape, inner, strict=True)
    )
    return shard, inner


def _regular_grid(chunk_shape: tuple[int, ...]) -> RegularChunkGridObject:
    """The regular chunk grid metadata for one chunk shape."""
    return {"name": "regular", "configuration": {"chunk_shape": chunk_shape}}


def _native_band_attributes(source_attrs: Mapping[str, object]) -> dict[str, object]:
    """The attributes of a band of a *native* level, as the ESA product packs
    it (uint16): input attributes mapped and carried."""
    attributes: dict[str, object] = {
        "_FillValue": source_attrs.get("fill_value", 0),
        "units": "1",
    }
    for key in _BAND_ATTR_CARRY:
        if key in source_attrs:
            attributes[key] = source_attrs[key]
    return normalize_cf_array_attrs(attributes, np.dtype("uint16"))


def _band_array(
    attributes: dict[str, object],
    shape: tuple[int, ...],
    data_type: str | Mapping[str, object],
    fill_value: FillValue,
    dimension_names: tuple[str, ...],
    typesize: int,
    policy: WritePolicy,
    filters: tuple[ScaleOffsetCodecObject, CastValueCodecObject] | tuple[()] = (),
) -> DataArray:
    """
    One data array document, chunked and compressed by `policy`, with the
    blosc-zstd compressor after the array -> array `filters`: one shard of
    inner chunks, or a plain chunk grid. An array that fits in one inner
    chunk is never sharded: the shard would hold that one chunk and cost a
    reader an index request for nothing.
    """
    shard, inner = _shard_and_inner(shape, policy.spatial_chunk)
    sharded = policy.enable_sharding and shard != inner
    compressor: BloscCodecObject = {
        "name": "blosc",
        "configuration": {
            "typesize": typesize,
            "cname": "zstd",
            "clevel": policy.compression_level,
            "shuffle": "shuffle",
            "blocksize": 0,
        },
    }
    # create_default supplies the `/` chunk key encoding
    array = DataArray.create_default(
        attributes=attributes,
        shape=shape,
        data_type=data_type,
        fill_value=fill_value,
        chunk_grid=_regular_grid(shard if sharded else inner),
        codecs=(*filters, _BYTES_LITTLE, compressor),
        dimension_names=dimension_names,
    )
    if not sharded:
        return array
    # each chunk of the grid becomes a shard of `inner` chunks: the pipeline
    # moves inside the shard, and the index is little-endian bytes plus crc32c,
    # at the end
    return array.with_sharding_codec(inner)


def _number(value: object) -> float | None:
    """`value` as a float, if it is a JSON number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _packed_array(
    attributes: dict[str, object],
    shape: tuple[int, ...],
    dimension_names: tuple[str, ...],
    dtype: np.dtype,
    policy: WritePolicy,
) -> DataArray:
    """
    One packed data array (a reflectance band, or a CF-packed carried array
    such as `aot`). `attributes` describe the array as the ESA product packs
    it: integers of `dtype` with CF `scale_factor` and `add_offset`, and the
    nodata integer as `_FillValue` (the fill value too; zero when it declares
    none). That is the stored form, unless `policy` asks for the
    `scale_offset` codec and the packing is not trivial: then the array stores
    the decoded float32 values, which the `scale_offset` and `cast_value`
    codecs pack into the same integers, NaN is the fill value and maps to the
    nodata integer (the lowest integer of `dtype` when it declares none), and
    the CF packing attributes are dropped.
    """
    data_type = parse_dtype_v3(dtype, scope=GEOZARR_SCOPE)
    nodata = attributes.get("_FillValue")
    declared = nodata if isinstance(nodata, int) and not isinstance(nodata, bool) else None
    scale_factor = _number(attributes.get("scale_factor", 1.0))
    add_offset = _number(attributes.get("add_offset", 0.0))
    if (
        not policy.scale_offset_codec
        or scale_factor is None
        or add_offset is None
        or (scale_factor, add_offset) == (1.0, 0.0)
    ):
        fill_value: FillValue = 0 if declared is None else declared
        return _band_array(
            attributes, shape, data_type, fill_value, dimension_names, dtype.itemsize, policy
        )
    sentinel = int(np.iinfo(dtype).min) if declared is None else declared
    # zarr-python leaves out a parameter at its default (offset 0, scale 1)
    scale_offset: ScaleOffsetCodecObject = {"name": "scale_offset", "configuration": {}}
    if add_offset != 0.0:
        scale_offset["configuration"]["offset"] = add_offset
    if scale_factor != 1.0:
        scale_offset["configuration"]["scale"] = 1.0 / scale_factor
    cast_value: CastValueCodecObject = {
        "name": "cast_value",
        "configuration": {
            "data_type": dtype.name,
            "scalar_map": {"encode": (("NaN", sentinel),), "decode": ((sentinel, "NaN"),)},
        },
    }
    decoded = {key: value for key, value in attributes.items() if key not in _CF_PACKING_ATTRS}
    decoded["_FillValue"] = _NAN_FLOAT64_B64
    return _band_array(
        decoded,
        shape,
        "float32",
        "NaN",
        dimension_names,
        dtype.itemsize,
        policy,
        filters=(scale_offset, cast_value),
    )


#: The stored data type of the reflectance bands.
_REFLECTANCE_DTYPE: Final = np.dtype("uint16")


SpatialGroupAttrs = TypedDict(
    "SpatialGroupAttrs",
    {
        "proj:code": str,
        "spatial:bbox": list[float],
        "spatial:dimensions": list[str],
        "spatial:registration": str,
        "spatial:shape": list[int],
        "spatial:transform": list[float],
        "zarr_conventions": list[ConventionMetadataObject],
    },
    closed=True,
)
"""The spatial/proj convention attributes of one georeferenced group (a
resolution dataset or a pyramid level), which always carries every key;
the per-key value types are zarr-cm's."""

LatLonGroupAttrs = TypedDict(
    "LatLonGroupAttrs",
    {
        "proj:code": str,
        "spatial:bbox": list[float],
        "spatial:dimensions": list[str],
        "spatial:registration": str,
        "spatial:shape": list[int],
        "spatial:transform": list[float],
        "zarr_conventions": list[ConventionMetadataObject],
    },
)
"""The spatial/proj convention attributes of a group on a regular geographic
grid (`_lat_lon_attributes`), which always carries every key."""


class LayoutTransform(TypedDict, closed=True):
    """How a pyramid level derives from the level before it: the whole-number
    coarsening factor per axis, and no offset."""

    scale: list[int]
    translation: list[float]


LayoutEntry = TypedDict(
    "LayoutEntry",
    {
        "asset": str,
        "derived_from": NotRequired[str],
        "spatial:shape": list[int],
        "spatial:transform": list[float],
        "transform": NotRequired[LayoutTransform],
    },
    closed=True,
)
"""One level of a multiscales layout, with its grid. The finest level has no
`derived_from` and no `transform`."""


class MultiscalesLayout(TypedDict, closed=True):
    """
    The `multiscales` attribute of a pyramid group. zarr-cm's
    `MultiscalesAttrs` describes the convention; this is the exact form the
    converter writes, which stores the coarsening factors as integers.
    """

    layout: list[LayoutEntry]
    resampling_method: str


MultiscaleGroupAttrs = TypedDict(
    "MultiscaleGroupAttrs",
    {
        "multiscales": MultiscalesLayout,
        "proj:code": str,
        "spatial:bbox": list[float],
        "spatial:dimensions": list[str],
        "spatial:registration": str,
        "spatial:shape": list[int],
        "spatial:transform": list[float],
        "zarr_conventions": list[ConventionMetadataObject],
    },
    closed=True,
)
"""The attributes of a multiscale pyramid's root group: the multiscales
layout plus the finest level's georeferencing, its `spatial:shape` with
its `spatial:transform` so the transform says what grid it describes
(EOPF-Explorer/data-model#355)."""


# ---------------------------------------------------------------------------
# the output model: the hierarchy `plan_geozarr` returns


class ReflectanceLevelMembers(TypedDict, closed=True, total=False):
    """
    The members of one reflectance pyramid level: the `x` and `y` coordinate
    arrays, always, and the bands the level holds (which depend on the
    product level and the resolution).

    The bands are declared first because a validated level holds its members
    in this order, and the bands come before the coordinates when the level
    is walked.
    """

    b01: DataArray
    b02: DataArray
    b03: DataArray
    b04: DataArray
    b05: DataArray
    b06: DataArray
    b07: DataArray
    b08: DataArray
    b8a: DataArray
    b09: DataArray
    b10: DataArray
    b11: DataArray
    b12: DataArray
    x: Required[DataArray]
    y: Required[DataArray]


class ReflectanceLevel(GroupSpecV3[SpatialGroupAttrs, ReflectanceLevelMembers]):
    """One level of the reflectance pyramid (`r10m` ... `r720m`)."""


class ReflectanceMembers(TypedDict, closed=True):
    """The levels of the reflectance pyramid: one per `REFLECTANCE_SCALE_LEVELS` entry."""

    r10m: ReflectanceLevel
    r20m: ReflectanceLevel
    r60m: ReflectanceLevel
    r120m: ReflectanceLevel
    r360m: ReflectanceLevel
    r720m: ReflectanceLevel


class ReflectancePyramid(GroupSpecV3[MultiscaleGroupAttrs, ReflectanceMembers]):
    """The `measurements/reflectance` multiscale group."""


class MeasurementsMembers(TypedDict, closed=True):
    """The members of the `measurements` group."""

    reflectance: ReflectancePyramid


class MeasurementsGroup(GroupSpecV3[Mapping[str, object], MeasurementsMembers]):
    """The `measurements` group."""


class AuxiliaryLevelMembers(TypedDict, extra_items=DataArray):
    """
    The members of one level of an auxiliary pyramid: the `x` and `y`
    coordinate arrays, and the level's variables, named as the input names
    them.
    """

    x: DataArray
    y: DataArray


class AuxiliaryLevel(GroupSpecV3[SpatialGroupAttrs, AuxiliaryLevelMembers]):
    """One level of an auxiliary pyramid (a classification mask or the cloud probabilities)."""


class AuxiliaryPyramid(GroupSpecV3[MultiscaleGroupAttrs, Mapping[str, AuxiliaryLevel]]):
    """
    An auxiliary multiscale group, its levels named by resolution (`r20m`
    ...): the levels `AUX_MULTISCALE_LEVELS` lists for the group's path.
    """


class CarriedDataset(GroupSpecV3[Mapping[str, object], Mapping[str, DataArray]]):
    """
    A dataset carried from the input: its arrays, named as the input names
    them. Its attributes are the spatial and proj convention attributes when
    it is georeferenced, and the input group's attributes otherwise.
    """


class BandMaskGroupMembers(TypedDict, closed=True, total=False):
    """The native resolutions of a group of per-band masks."""

    r10m: CarriedDataset
    r20m: CarriedDataset
    r60m: CarriedDataset


class BandMaskGroup(GroupSpecV3[Mapping[str, object], BandMaskGroupMembers]):
    """Per-band masks at the native resolutions: `quality/mask` and
    `conditions/mask/detector_footprint`."""


class ConditionsMaskGroupMembers(TypedDict, closed=True, total=False):
    """The members of `conditions/mask`. An L1C product has no L2A classification."""

    detector_footprint: BandMaskGroup
    l1c_classification: AuxiliaryPyramid
    l2a_classification: AuxiliaryPyramid


class ConditionsMaskGroup(GroupSpecV3[Mapping[str, object], ConditionsMaskGroupMembers]):
    """The `conditions/mask` group."""


class MeteorologyGroupMembers(TypedDict, closed=True, total=False):
    """The members of `conditions/meteorology`: one dataset per data source."""

    cams: CarriedDataset
    ecmwf: CarriedDataset


class MeteorologyGroup(GroupSpecV3[Mapping[str, object], MeteorologyGroupMembers]):
    """The `conditions/meteorology` group."""


class ConditionsGroupMembers(TypedDict, closed=True, total=False):
    """The members of `conditions`. Not every baseline carries `meteorology`."""

    geometry: CarriedDataset
    mask: ConditionsMaskGroup
    meteorology: MeteorologyGroup


class ConditionsGroup(GroupSpecV3[Mapping[str, object], ConditionsGroupMembers]):
    """The `conditions` group."""


class QualityGroupMembers(TypedDict, closed=True, total=False):
    """
    The members of `quality`. Only an L2A product has `atmosphere` and
    `probability`. The input's quicklook groups are not planned: they
    duplicate RGB data derivable from the reflectance bands
    (EOPF-Explorer/data-model#81).

    The members are declared in the order the input model declares them: a
    validated group holds its members in declaration order, and the order
    the datasets are walked in decides which array gets a STAC asset key
    that two of them would share.
    """

    atmosphere: AuxiliaryPyramid
    probability: AuxiliaryPyramid
    mask: BandMaskGroup


class QualityGroup(GroupSpecV3[Mapping[str, object], QualityGroupMembers]):
    """The `quality` group."""


class Sentinel2GeoZarrMembers(TypedDict, closed=True):
    """
    The members of the planned root group. `conditions` or `quality` is
    absent when the input holds nothing to carry there.
    """

    measurements: MeasurementsGroup
    conditions: NotRequired[ConditionsGroup]
    quality: NotRequired[QualityGroup]


class Sentinel2GeoZarr(GroupSpecV3[Mapping[str, object], Sentinel2GeoZarrMembers]):
    """The GeoZarr hierarchy planned for a Sentinel-2 product."""


def _spatial_dataset_attributes(
    transform: tuple[float, float, float, float, float, float],
    shape: tuple[int, ...],
    epsg: int,
) -> SpatialGroupAttrs:
    """The spatial/proj convention attributes of one spatial dataset's group."""
    res_x, _, x0, _, res_y, y0 = transform
    rows, cols = shape
    return {
        "proj:code": f"EPSG:{epsg}",
        "spatial:bbox": [x0, y0 + rows * res_y, x0 + cols * res_x, y0],
        "spatial:dimensions": ["y", "x"],
        "spatial:registration": "pixel",
        "spatial:shape": list(shape),
        "spatial:transform": list(transform),
        "zarr_conventions": [SPATIAL_CMO, PROJ_CMO],
    }


def _level_spatial_attributes(
    *,
    meters: int,
    shape: tuple[int, ...],
    origin: tuple[float, float],
    epsg: int,
) -> SpatialGroupAttrs:
    """The spatial/proj convention attributes of one pyramid level's group."""
    x0, y0 = origin
    resolution = float(meters)
    return _spatial_dataset_attributes((resolution, 0.0, x0, 0.0, -resolution, y0), shape, epsg)


_TileGeoreferencing = tuple[tuple[float, float], int]
"""The tile's (origin, EPSG), as the reflectance pyramid is georeferenced."""

_PlannedBand = tuple[dict[str, object], tuple[int, ...], tuple[str, ...]]
"""A planned reflectance band before its stored form is chosen: the packed
attributes, the shape and the dimension names."""

GEOMETRY_PATH = "conditions/geometry"
"""The group of the sun and viewing angle grids: node-registered, in the tile CRS."""


def plan_reflectance(
    root: Sentinel2Root, policy: WritePolicy = DEFAULT_WRITE_POLICY
) -> ReflectancePyramid:
    """
    Plan the GeoZarr `measurements/reflectance` multiscale group of a
    Sentinel-2 product: one level group per entry of
    `REFLECTANCE_SCALE_LEVELS`, native levels carried from the input (with
    the product level's finer bands injected), coarser levels derived from
    the level before them, each holding uint16 band arrays and `x`/`y`
    coordinates (the input's own arrays on a native level; on a generated one,
    the previous level's data type when it is a float, else float64), under a
    multiscales layout attribute. `policy` chunks, compresses and packs the
    bands.
    """
    return _plan_reflectance(root, policy)[0]


def _input_bands(level: Sentinel2ResolutionDataset) -> dict[str, AnyArraySpec]:
    """The band arrays of one input resolution dataset, by name (`b02`, `b8a`, ...)."""
    return {
        name: member
        for name, member in level.members.items()
        if name.startswith("b") and is_array_spec(member)
    }


def _plan_reflectance(
    root: Sentinel2Root, policy: WritePolicy
) -> tuple[ReflectancePyramid, _TileGeoreferencing]:
    """`plan_reflectance`, with the tile georeferencing the pyramid was planned in."""
    level = product_level(root)
    reflectance = root.members["measurements"].members["reflectance"]
    # the resolution datasets a product can hold, by metres
    candidates = {
        10: reflectance.members.get("r10m"),
        20: reflectance.members.get("r20m"),
        60: reflectance.members.get("r60m"),
    }
    input_levels: dict[int, Sentinel2ResolutionDataset] = {
        meters: member for meters, member in candidates.items() if member is not None
    }

    if not input_levels:
        msg = "The product's reflectance group holds none of the known resolution datasets"
        raise ValueError(msg)

    # the georeferencing of the pyramid: origin and EPSG from any finest-level
    # band, else from the product-level declaration (Zarr V3 baselines carry
    # proj attributes only on stac_discovery, not on the band arrays)
    finest_meters_in = min(input_levels)
    first_band = next(iter(_input_bands(input_levels[finest_meters_in]).items()), None)
    if first_band is None:
        msg = f"The r{finest_meters_in}m resolution dataset holds no band arrays"
        raise ValueError(msg)
    first_band_name = first_band[0]
    first_band_attrs = _attrs(first_band[1])
    transform = first_band_attrs.get("proj:transform")
    band_epsg = first_band_attrs.get("proj:epsg")
    if (
        isinstance(transform, (list, tuple))
        and len(transform) >= 6
        and isinstance(band_epsg, (int, str))
    ):
        origin = (float(transform[2]), float(transform[5]))
        epsg = int(band_epsg)
    else:
        product = _product_proj(root)
        if product is None:
            msg = (
                f"Band {first_band_name!r} carries no usable proj:transform/proj:epsg "
                "and the product declares no stac_discovery proj georeferencing"
            )
            raise ValueError(msg)
        origin, epsg = product

    # per-level planned bands, by name: the packed attributes, shape and
    # dimension names, from which a coarser level derives its bands
    planned_levels: dict[int, dict[str, _PlannedBand]] = {}
    level_attributes: dict[int, SpatialGroupAttrs] = {}
    previous_meters: int | None = None
    layout: list[LayoutEntry] = []
    levels: dict[int, ReflectanceLevel] = {}

    for meters in REFLECTANCE_SCALE_LEVELS:
        planned: dict[str, _PlannedBand] = {}
        native_level = input_levels.get(meters)
        if native_level is not None:
            for name, member in _input_bands(native_level).items():
                planned[name] = (
                    _native_band_attributes(_attrs(member)),
                    tuple(member.shape),
                    _dims_of(member) or ("y", "x"),
                )
            if not planned:
                msg = f"The r{meters}m resolution dataset holds no band arrays"
                raise ValueError(msg)
            level_shape = next(iter(planned.values()))[1]
            # inject finer bands so they propagate through the overview chain
            for band_name in sorted(INJECTED_BANDS.get(level, {}).get(meters, ())):
                if band_name in planned:
                    continue
                for src_meters in sorted(input_levels):
                    if src_meters >= meters:
                        break
                    src_member = _input_bands(input_levels[src_meters]).get(band_name)
                    if src_member is None:
                        continue
                    planned[band_name] = (
                        _native_band_attributes(_attrs(src_member)),
                        level_shape,
                        _dims_of(src_member) or ("y", "x"),
                    )
                    break
        else:
            if previous_meters is None:
                msg = (
                    f"The finest pyramid level (r{meters}m) is not in the input, "
                    "so there is nothing to derive the coarser levels from"
                )
                raise ValueError(msg)
            factor = meters // previous_meters
            # a coarsened band keeps its attributes verbatim
            for name, (attributes, shape, dims) in planned_levels[previous_meters].items():
                planned[name] = (attributes, tuple(dim // factor for dim in shape), dims)
            level_shape = next(iter(planned.values()))[1]

        # a band's carried short_name is written for this level (#351)
        bands = {
            name: _packed_array(
                _with_level_short_name(attributes, name, meters),
                shape,
                dims,
                _REFLECTANCE_DTYPE,
                policy,
            )
            for name, (attributes, shape, dims) in planned.items()
        }
        planned_levels[meters] = planned
        rows, cols = level_shape
        shape2d = (rows, cols)
        x_source = None if native_level is None else native_level.members.get("x")
        y_source = None if native_level is None else native_level.members.get("y")
        previous_level = None if previous_meters is None else levels[previous_meters]
        level_attributes[meters] = _level_spatial_attributes(
            meters=meters, shape=shape2d, origin=origin, epsg=epsg
        )
        # the band names are known only at run time, so the level is validated
        # here: a name the closed members type does not list is refused
        levels[meters] = ReflectanceLevel.model_validate(
            {
                "attributes": level_attributes[meters],
                "members": {
                    **bands,
                    "x": _plan_level_coordinate(
                        "x",
                        cols,
                        x_source,
                        None if previous_level is None else previous_level.members["x"],
                        policy,
                    ),
                    "y": _plan_level_coordinate(
                        "y",
                        rows,
                        y_source,
                        None if previous_level is None else previous_level.members["y"],
                        policy,
                    ),
                },
            }
        )

        level_shape2d = list(shape2d)
        level_transform = [float(meters), 0.0, origin[0], 0.0, -float(meters), origin[1]]
        entry: LayoutEntry = {
            "asset": f"r{meters}m",
            "spatial:shape": level_shape2d,
            "spatial:transform": level_transform,
        }
        if previous_meters is not None:
            factor = meters // previous_meters
            entry = {
                "asset": f"r{meters}m",
                "derived_from": f"r{previous_meters}m",
                "spatial:shape": level_shape2d,
                "spatial:transform": level_transform,
                "transform": {"scale": [factor, factor], "translation": [0.0, 0.0]},
            }
        layout.append(entry)
        previous_meters = meters

    finest_meters = REFLECTANCE_SCALE_LEVELS[0]
    finest_level_attrs = level_attributes[min(input_levels)]
    group_attributes: MultiscaleGroupAttrs = {
        "multiscales": {"layout": layout, "resampling_method": "average"},
        "proj:code": f"EPSG:{epsg}",
        "spatial:bbox": finest_level_attrs["spatial:bbox"],
        "spatial:dimensions": ["y", "x"],
        "spatial:registration": "pixel",
        "spatial:shape": level_attributes[finest_meters]["spatial:shape"],
        "spatial:transform": [
            float(finest_meters),
            0.0,
            origin[0],
            0.0,
            -float(finest_meters),
            origin[1],
        ],
        "zarr_conventions": [MULTISCALES_CMO, SPATIAL_CMO, PROJ_CMO],
    }
    pyramid = ReflectancePyramid(
        attributes=group_attributes,
        members={
            "r10m": levels[10],
            "r20m": levels[20],
            "r60m": levels[60],
            "r120m": levels[120],
            "r360m": levels[360],
            "r720m": levels[720],
        },
    )
    return pyramid, (origin, epsg)


# ---------------------------------------------------------------------------
# conditions and quality

#: Groups that get a multiscale pyramid, with their levels in metres (the
#: converter's aux multiscale specs); levels present in the input are reused,
#: the rest are coarsened from the level before them.
AUX_MULTISCALE_LEVELS: dict[str, tuple[int, ...]] = {
    "conditions/mask/l1c_classification": (60, 120, 360, 720),
    "conditions/mask/l2a_classification": (20, 60, 120, 360, 720),
    "quality/probability": (20, 60, 120, 360, 720),
    "quality/atmosphere": (10, 20, 60, 120, 360, 720),
}

#: The CF scaling attributes.
_CF_SCALING_ATTRS = ("scale_factor", "add_offset")

#: Group attribute keys never carried: the source's CF `Conventions` claim,
#: which the output does not make (`proj` and `spatial` are its
#: georeferencing; EOPF-Explorer/data-model#353).
_DROPPED_GROUP_ATTRS = frozenset({"Conventions"})

CoordinateValues = Callable[[str], "np.ndarray | None"]
"""Looks up the stored values of the input array at an output-plan path (None
when the input holds no array there); the plan reads only the small 1-D
coordinate arrays a group's georeferencing is derived from."""


def _attrs(node: AnyArraySpec | AnyGroupSpec) -> Mapping[str, object]:
    """The attributes of an input node, as its document holds them (an
    attributes model dumped by its aliases)."""
    return node.to_metadata_json().get("attributes", {})


def _carried_group_attributes(group: AnyGroupSpec) -> dict[str, object]:
    """A carried group's attributes, without the keys never carried."""
    return {key: value for key, value in _attrs(group).items() if key not in _DROPPED_GROUP_ATTRS}


def _in_longitude_range(longitude: float) -> float:
    """`longitude` moved by whole turns into [-180, 180] when outside it, else as it is."""
    if -180.0 <= longitude <= 180.0:
        return longitude
    wrapped = (longitude + 180.0) % 360.0 - 180.0
    # a positive multiple of 180 lands on the antimeridian's eastern spelling
    return 180.0 if wrapped == -180.0 and longitude > 0 else wrapped


def _regular_axis(values: np.ndarray, name: str) -> tuple[float, float]:
    """
    The (first value, step) of a regularly spaced 1-D coordinate. The step is
    taken from the end points, which averages out the rounding of coordinates
    stored as float32, and spacing within a thousandth of it counts as regular.
    Raises `ValueError` for fewer than two values, NaN, or irregular spacing,
    which no affine transform describes.
    """
    values = np.asarray(values, dtype="float64")
    if values.ndim != 1 or values.size < 2:
        msg = f"The {name} coordinate needs at least two values, got shape {values.shape}"
        raise ValueError(msg)
    step = float(values[-1] - values[0]) / (values.size - 1)
    if step == 0 or not np.allclose(np.diff(values), step, rtol=1e-3, atol=0.0):
        msg = f"The {name} coordinate is not regularly spaced, so no transform describes it"
        raise ValueError(msg)
    return float(values[0]), step


def _lat_lon_attributes(latitude: np.ndarray, longitude: np.ndarray) -> LatLonGroupAttrs:
    """
    The `proj` and `spatial` attributes of a group on a regular geographic
    grid, from its 1-D `latitude` and `longitude` coordinate values
    (EOPF-Explorer/data-model#353). The values are grid points, so the
    registration is `node`: the transform maps an index to a point, its
    origin the first point, and a decreasing latitude gives a negative step;
    the bbox spans the outer points. Longitudes are unwrapped first, so a grid
    crossing the antimeridian (or 0/360 degrees) keeps a regular step. Refuses
    irregular spacing, which no affine transform describes, and NaN values.
    """
    lat = np.asarray(latitude, dtype="float64")
    lon = np.asarray(longitude, dtype="float64")
    if lon.ndim == 1 and lon.size > 1 and not np.isnan(lon).any():
        lon = np.unwrap(lon, period=360.0)
    lat0, dlat = _regular_axis(lat, "latitude")
    lon0, dlon = _regular_axis(lon, "longitude")
    # the bbox longitudes back in [-180, 180]: a grid crossing the antimeridian
    # gets west > east, as STAC and GeoJSON spell the crossing
    west, east = (_in_longitude_range(float(value)) for value in (lon.min(), lon.max()))
    return {
        "proj:code": "EPSG:4326",
        "spatial:bbox": [west, float(lat.min()), east, float(lat.max())],
        "spatial:dimensions": ["latitude", "longitude"],
        "spatial:registration": "node",
        "spatial:shape": [int(lat.size), int(lon.size)],
        "spatial:transform": [dlon, 0.0, lon0, 0.0, dlat, lat0],
        "zarr_conventions": [SPATIAL_CMO, PROJ_CMO],
    }


def _with_level_short_name(
    attributes: dict[str, object], name: str, meters: int | None
) -> dict[str, object]:
    """
    `attributes` with a carried `short_name` written for the level the array
    is in, `<variable>_r<resolution>m`: a source `short_name` names the source
    level (and a coarsened level copied it verbatim), and the source styles
    are mixed (EOPF-Explorer/data-model#351). Outside a level group, or
    without a `short_name`, the attributes are returned as they are.
    """
    if meters is None or "short_name" not in attributes:
        return attributes
    return {**attributes, "short_name": f"{name}_r{meters}m"}


def _sanitized_attributes(
    attrs: Mapping[str, object], *, decoded_float: bool, dtype: np.dtype[Any]
) -> dict[str, object]:
    """
    The input attributes the converter keeps on an array, by the converter's
    own rule (`sanitize_array_attrs`), with the raw-encoding leftovers of an
    array it decodes (`decoded_float`) put right. The CF attributes are put
    right for `dtype`, the input array's data type: a `valid_min` or
    `valid_max` outside the range of its integers cannot describe them.
    """
    return sanitize_array_attrs(dict(attrs), is_decoded_float=decoded_float, dtype=dtype)


def _reads_as_float(attrs: Mapping[str, object], dtype: np.dtype) -> bool:
    """
    Whether the converter holds the array as floats, as xarray reads it with
    CF decoding: float arrays, and integer arrays that declare a CF
    `_FillValue` and no scaling (a trivial scaling makes the converter restore
    the integers; a non-trivial one makes the array CF-packed). The converter
    drops the raw-encoding attributes of those.
    """
    if dtype.kind == "f":
        return True
    return (
        dtype.kind in "iu"
        and "_FillValue" in attrs
        and not any(key in attrs for key in _CF_SCALING_ATTRS)
    )


def _float_json(value: float) -> FillValue:
    """A float fill value in the JSON form zarr-python writes."""
    if np.isnan(value):
        return "NaN"
    if np.isinf(value):
        return "Infinity" if value > 0 else "-Infinity"
    return value


def _float_fill(attrs: Mapping[str, object], dtype: np.dtype) -> tuple[str, FillValue]:
    """
    The `_FillValue` attribute (in xarray's base64 spelling) and the fill
    value the converter writes for a float data array. A CF `_FillValue` is
    both. The EOPF `fill_value` attribute, when the array declares no CF one,
    is declared as `_FillValue` over the NaN fill. With neither, both are NaN.
    """
    stored = attrs.get("_FillValue")
    if isinstance(stored, str | int | float) and not isinstance(stored, bool):
        nodata = float(np.asarray(FillValueCoder.decode(stored, dtype), dtype=np.float64))
        return FillValueCoder.encode(nodata, dtype), _float_json(nodata)
    declared = attrs.get("fill_value")
    if isinstance(declared, str):
        # xarray coerces a numeric string to the array's floats
        try:
            declared = float(declared)
        except ValueError:
            declared = None
    value = _number(declared)
    if value is not None:
        # xarray casts the declared nodata to the array's data type
        return FillValueCoder.encode(float(dtype.type(value)), dtype), "NaN"
    return _NAN_FLOAT64_B64, "NaN"


def _nodata(attrs: Mapping[str, object]) -> int | None:
    """
    The declared nodata integer of an integer input array: its CF
    `_FillValue`, else the EOPF `fill_value` attribute (the only one Zarr V3
    CPM products declare). Each may be an integer, an integral float or an
    integer string, as the converter's `int()` reads it. None when it
    declares neither.
    """
    for key in ("_FillValue", "fill_value"):
        value = attrs.get(key)
        if isinstance(value, str):
            # xarray coerces a numeric string to the array's integers
            try:
                value = int(value)
            except ValueError:
                continue
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def _cf_packing(attrs: Mapping[str, object], dtype: np.dtype) -> tuple[float, float] | None:
    """
    The (scale_factor, add_offset) of an input array the converter treats as
    CF-packed: integers with a non-trivial scaling. None for any other array.
    """
    if not any(key in attrs for key in _CF_SCALING_ATTRS) or dtype.kind not in "iu":
        return None
    scale_factor = _number(attrs.get("scale_factor", 1.0))
    add_offset = _number(attrs.get("add_offset", 0.0))
    if scale_factor is None or add_offset is None or (scale_factor, add_offset) == (1.0, 0.0):
        return None
    return scale_factor, add_offset


def _plan_carried_array(
    name: str,
    array: AnyArraySpec,
    policy: WritePolicy,
    *,
    meters: int | None = None,
) -> DataArray:
    """
    One carried (non-reflectance) array, translated to its output document as
    the converter writes it:

    - a fixed-length unicode or bytes label array (the geometry `angle`,
      `band` and `detector` coordinates) is stored as `string` (#356);
    - any other coordinate array (one whose only dimension is its own name,
      `x` and `y` included) keeps its data type, uncompressed, in one chunk;
    - a CF-packed integer array is a packed data array (see `_packed_array`),
      its nodata integer declared as `_FillValue`;
    - any other data array keeps its data type, without a trivial scaling;
      floats declare their nodata as `_FillValue` (see `_float_fill`, NaN
      when they declare none), and integers declare their nodata integer
      (SCL its NO_DATA class when it has none) as `_FillValue` and fill value.

    Data arrays are chunked and compressed by `policy`. In a level group
    (`meters`), a carried `short_name` is written for the level (#351).
    """
    attrs = _attrs(array)
    dims = _dims_of(array)
    if len(dims) != len(array.shape):
        msg = f"Array {name!r} does not name each of its dimensions"
        raise TypeError(msg)
    shape = array.shape
    parsed = _numpy_dtype(array)
    is_float = parsed.kind == "f"
    data_type = array.data_type

    if parsed.kind in "US":
        # fixed-length unicode or bytes labels (the geometry `angle`, `band`
        # and `detector` coordinates) are stored as the registered `string`
        # data type, which every Zarr V3 reader can read, instead of the
        # unregistered `fixed_length_utf32` / `null_terminated_bytes` (#356);
        # create_default supplies its `vlen-utf8` codec, the empty fill and
        # one chunk
        return DataArray.create_default(
            attributes=_with_level_short_name(
                _sanitized_attributes(attrs, decoded_float=False, dtype=parsed), name, meters
            ),
            shape=shape,
            data_type="string",
            dimension_names=dims,
        )

    if dims == (name,):
        # a coordinate array: one chunk, uncompressed (create_default supplies
        # the one-chunk grid and the `/` chunk key encoding)
        attributes = _sanitized_attributes(attrs, decoded_float=False, dtype=parsed)
        if is_float:
            attributes["_FillValue"] = _NAN_FLOAT64_B64
        return DataArray.create_default(
            attributes=_with_level_short_name(attributes, name, meters),
            shape=shape,
            data_type=data_type,
            fill_value="NaN"
            if is_float
            else dtype_default_fill_value(data_type, scope=GEOZARR_SCOPE),
            codecs=(_BYTES_LITTLE,),
            dimension_names=dims,
        )

    packing = _cf_packing(attrs, parsed)
    if packing is not None:
        attributes = _sanitized_attributes(attrs, decoded_float=True, dtype=parsed)
        attributes["scale_factor"], attributes["add_offset"] = packing
        nodata = _nodata(attrs)
        if nodata is not None:
            attributes["_FillValue"] = nodata
        return _packed_array(
            _with_level_short_name(attributes, name, meters), shape, dims, parsed, policy
        )

    attributes = {
        key: value
        for key, value in _sanitized_attributes(
            attrs, decoded_float=_reads_as_float(attrs, parsed), dtype=parsed
        ).items()
        if key not in _CF_SCALING_ATTRS
    }
    fill_value: FillValue
    if is_float:
        attributes["_FillValue"], fill_value = _float_fill(attrs, parsed)
    else:
        nodata = _nodata(attrs)
        if nodata is None and name == "scl":
            # the converter declares the SCL NO_DATA class when the source declares none
            nodata = SCL_NODATA
        if nodata is not None:
            attributes["_FillValue"] = nodata
        fill_value = (
            dtype_default_fill_value(data_type, scope=GEOZARR_SCOPE) if nodata is None else nodata
        )
    if name == "scl":
        # the converter's SCL flag table fills the keys the source lacks: the
        # source's own flag attributes win
        for key, value in SCL_ATTRS.items():
            attributes.setdefault(key, value)
    return _band_array(
        _with_level_short_name(attributes, name, meters),
        shape,
        data_type,
        fill_value,
        dims,
        parsed.itemsize,
        policy,
    )


def _plan_level_coordinate(
    name: str,
    size: int,
    source: AnyArraySpec | None,
    previous: DataArray | None,
    policy: WritePolicy,
) -> DataArray:
    """
    The `x` or `y` array of one pyramid level. A native level carries the
    input's own coordinate array, data type and attributes included; a
    generated level, which has no input array, takes the attributes of the
    level before it (`previous`), as the converter derives each level from the
    one before it. Its values are block means of the previous level's, so a
    float coordinate keeps its data type and fill, and an integer one becomes
    NaN-filled float64.
    """
    if source is not None:
        return _plan_carried_array(name, source, policy)
    if previous is None:
        msg = f"The {name} coordinate of a generated level has no level before it"
        raise ValueError(msg)
    attributes = previous.attributes.model_dump()
    data_type = previous.data_type
    fill_value = previous.fill_value
    if _numpy_dtype(previous).kind != "f":
        data_type, fill_value = "float64", "NaN"
        attributes["_FillValue"] = _NAN_FLOAT64_B64
    # create_default supplies the one-chunk grid, the `/` chunk key encoding
    # and the little-endian bytes codec
    return DataArray.create_default(
        attributes=attributes,
        shape=(size,),
        data_type=data_type,
        fill_value=fill_value,
        dimension_names=(name,),
    )


def _generated_source(member: AnyArraySpec, factor: int) -> AnyArraySpec:
    """
    The input-shaped array a generated pyramid level derives from the level
    before it, coarsened by `factor`. The converter builds the level from the
    previous level's variable after sanitizing its attributes, so an array it
    holds as floats has lost its EOPF `fill_value` (its CF `_FillValue`, kept
    in the encoding, carries over).
    """
    shape = tuple(dim // factor for dim in member.shape)
    attrs = dict(_attrs(member))
    dtype = _numpy_dtype(member)
    if _cf_packing(attrs, dtype) is None and _reads_as_float(attrs, dtype):
        attrs.pop("fill_value", None)
    return member.replace(shape=shape, attributes=attrs)


def _carried_arrays(group: AnyGroupSpec) -> dict[str, AnyArraySpec]:
    """The group's non-scalar arrays (scalar arrays are dropped)."""
    return {
        name: member
        for name, member in group.members.items()
        if is_array_spec(member) and len(member.shape) > 0
    }


def _spatial_anchor(
    arrays: Mapping[str, AnyArraySpec],
) -> tuple[str, AnyArraySpec] | None:
    """The first array carrying proj attributes, with its name, if any."""
    for name, member in arrays.items():
        if "proj:epsg" in _attrs(member):
            return name, member
    return None


_Transform6 = tuple[float, float, float, float, float, float]


def _proj_of(name: str, array: AnyArraySpec) -> tuple[_Transform6, int]:
    """The (transform, EPSG) a proj-bearing input array carries."""
    attrs = _attrs(array)
    transform = attrs.get("proj:transform")
    if not isinstance(transform, (list, tuple)) or len(transform) < 6:
        msg = f"Array {name!r} carries no usable proj:transform"
        raise ValueError(msg)
    epsg = attrs.get("proj:epsg")
    if not isinstance(epsg, (int, str)) or isinstance(epsg, bool):
        msg = f"Array {name!r} carries no usable proj:epsg"
        raise TypeError(msg)
    a, b, c, d, e, f = (float(part) for part in transform[:6])
    return (a, b, c, d, e, f), int(epsg)


_LEVEL_GROUP = re.compile(r"r(\d+)m")
"""The name of a resolution level group (`r10m`, `r720m`), its metres captured."""


def level_meters(path: str) -> int | None:
    """The resolution in metres of the level group at `path` (`r10m`, or a path
    ending in it), or None if it is not a level group."""
    match = _LEVEL_GROUP.fullmatch(path.rsplit("/", 1)[-1])
    return int(match.group(1)) if match else None


def _dims_of(array: AnyArraySpec) -> tuple[str, ...]:
    """The dimension names an input array declares, or `()` when it names
    none (a `None` entry leaves that dimension unnamed)."""
    names = array.dimension_names
    if names is None or any(name is None for name in names):
        return ()
    return tuple(str(name) for name in names)


def _numpy_dtype(array: AnyArraySpec) -> np.dtype:
    """The numpy data type zarr-python reads an input array's Zarr V3 data type as."""
    return get_data_type_from_json(array.data_type, zarr_format=3).to_native_dtype()


def _node_grid_attributes(x: np.ndarray, y: np.ndarray, epsg: int) -> SpatialGroupAttrs:
    """
    The spatial/proj convention attributes of a node-registered grid in the
    tile CRS (the geometry angle grids, EOPF-Explorer/data-model#346): its
    values are at the grid nodes, so the transform's origin is `(x[0], y[0])`,
    not moved by a half cell, and the bbox spans the outer nodes.
    """
    x0, dx = _regular_axis(x, "x")
    y0, dy = _regular_axis(y, "y")
    x_last, y_last = x0 + dx * (len(x) - 1), y0 + dy * (len(y) - 1)
    return {
        "proj:code": f"EPSG:{epsg}",
        "spatial:bbox": [min(x0, x_last), min(y0, y_last), max(x0, x_last), max(y0, y_last)],
        "spatial:dimensions": ["y", "x"],
        "spatial:registration": "node",
        "spatial:shape": [len(y), len(x)],
        "spatial:transform": [dx, 0.0, x0, 0.0, dy, y0],
        "zarr_conventions": [SPATIAL_CMO, PROJ_CMO],
    }


def _derived_attributes(
    group_path: str,
    values: tuple[np.ndarray | None, np.ndarray | None],
    build: Callable[[np.ndarray, np.ndarray], Mapping[str, object]],
) -> Mapping[str, object] | None:
    """
    The attributes `build` derives from a group's coordinate `values`, or None
    when a value is missing or `build` refuses them: a grid no transform
    describes is carried without georeferencing, with a warning, rather than
    stopping the conversion.
    """
    first, second = values
    if first is None or second is None:
        return None
    try:
        return build(first, second)
    except ValueError as error:
        log.warning(
            "Carrying a group without the georeferencing its coordinates do not describe",
            group=group_path,
            reason=str(error),
        )
        return None


def _value_attributes(
    arrays: Mapping[str, AnyArraySpec],
    path: str,
    coordinate_values: CoordinateValues | None,
    tile: _TileGeoreferencing | None,
) -> Mapping[str, object] | None:
    """
    The `proj` and `spatial` attributes a carried dataset without proj
    attributes of its own derives from its coordinate values, or None: a
    regular geographic grid (the meteorology groups, #353) from its 1-D
    latitude/longitude, and the geometry angle grids (#346) from their x/y
    nodes, in the tile CRS.
    """
    if coordinate_values is None:
        return None

    def coordinates(first: str, second: str) -> tuple[np.ndarray | None, np.ndarray | None] | None:
        """The values of the group's 1-D `first` and `second` coordinates, if it has them."""
        docs = arrays.get(first), arrays.get(second)
        if docs[0] is None or docs[1] is None:
            return None
        if (_dims_of(docs[0]), _dims_of(docs[1])) != ((first,), (second,)):
            return None
        return coordinate_values(f"{path}/{first}"), coordinate_values(f"{path}/{second}")

    lat_lon = coordinates("latitude", "longitude")
    if lat_lon is not None:
        return _derived_attributes(path, lat_lon, _lat_lon_attributes)
    if tile is not None and path == GEOMETRY_PATH:
        x_y = coordinates("x", "y")
        if x_y is not None:
            epsg = tile[1]
            return _derived_attributes(path, x_y, lambda x, y: _node_grid_attributes(x, y, epsg))
    return None


def _tile_level_attributes(
    arrays: Mapping[str, AnyArraySpec], path: str, tile: _TileGeoreferencing | None
) -> SpatialGroupAttrs | None:
    """
    The attributes of a resolution level under `conditions/mask` or `quality`
    whose arrays carry no proj attributes (as in native Zarr V3 products):
    pixel-registered in the tile CRS from the tile origin at its resolution
    (EOPF-Explorer/data-model#346), or None.
    """
    meters = level_meters(path)
    if tile is None or meters is None or not path.startswith(("conditions/mask/", "quality/")):
        return None
    shape = next(
        (
            array.shape
            for array in arrays.values()
            if len(array.shape) == 2 and _dims_of(array) == ("y", "x")
        ),
        None,
    )
    if shape is None:
        return None
    origin, epsg = tile
    return _level_spatial_attributes(meters=meters, shape=shape, origin=origin, epsg=epsg)


def _plan_dataset(
    group: AnyGroupSpec,
    path: str,
    policy: WritePolicy,
    coordinate_values: CoordinateValues | None = None,
    tile: _TileGeoreferencing | None = None,
) -> CarriedDataset | None:
    """
    Plan one carried leaf dataset: every non-scalar array translated, and —
    when the dataset is georeferenced — the group's spatial attributes. A
    dataset is georeferenced by an array that carries proj attributes; failing
    that, from its coordinate values (the meteorology and geometry grids, see
    `_value_attributes`), or from the tile (`_tile_level_attributes`).
    Returns `None` for a dataset with no arrays to carry.
    """
    arrays = _carried_arrays(group)
    if not arrays:
        return None
    anchor = _spatial_anchor(arrays)
    meters = level_meters(path)
    members: dict[str, DataArray] = {
        name: _plan_carried_array(name, member, policy, meters=meters)
        for name, member in arrays.items()
    }
    if anchor is not None:
        transform, epsg = _proj_of(*anchor)
        return CarriedDataset(
            attributes=_spatial_dataset_attributes(transform, anchor[1].shape, epsg),
            members=members,
        )
    derived = _value_attributes(arrays, path, coordinate_values, tile) or _tile_level_attributes(
        arrays, path, tile
    )
    attributes = _carried_group_attributes(group)
    if derived is not None:
        attributes = {**attributes, **derived}
    return CarriedDataset(attributes=attributes, members=members)


def _plan_aux_multiscale(
    group: AnyGroupSpec,
    path: str,
    scale_levels: tuple[int, ...],
    policy: WritePolicy,
    product_proj: tuple[tuple[float, float], int] | None = None,
) -> AuxiliaryPyramid:
    """
    Plan an auxiliary multiscale group (a classification mask or the cloud
    probabilities): levels present in the input are carried, coarser levels
    derive from the level before them with their arrays' attributes verbatim,
    and the group gets the multiscales layout — resampled `nearest` when the
    arrays carry a flag table, `average` otherwise.
    """
    input_levels: dict[int, AnyGroupSpec] = {}
    for meters in scale_levels:
        member = group.members.get(f"r{meters}m")
        if is_group_spec(member):
            input_levels[meters] = member
    if not input_levels:
        msg = f"The {path} group holds none of the known resolution datasets"
        raise ValueError(msg)

    finest_arrays = {
        name: member
        for name, member in _carried_arrays(input_levels[min(input_levels)]).items()
        if name not in ("x", "y")
    }
    anchor = _spatial_anchor(finest_arrays)
    if anchor is not None:
        transform, epsg = _proj_of(*anchor)
        origin = (transform[2], transform[5])
    elif product_proj is not None:
        # Zarr V3 baselines carry no proj attributes on the mask arrays; the
        # pyramid is georeferenced from the product-level declaration instead
        origin, epsg = product_proj
    else:
        msg = f"The {path} group's finest level carries no proj attributes"
        raise ValueError(msg)

    # per level, the input arrays its variables are planned from: a coarser
    # level plans the arrays of the level before it at its own shape, so a
    # coarsened variable keeps the attributes and stored form verbatim
    source_levels: dict[int, dict[str, AnyArraySpec]] = {}
    level_attributes: dict[int, SpatialGroupAttrs] = {}
    members_out: dict[str, AuxiliaryLevel] = {}
    layout: list[LayoutEntry] = []
    previous_meters: int | None = None
    uses_flags = False

    for meters in scale_levels:
        native = meters in input_levels
        if native:
            sources = {
                name: member
                for name, member in _carried_arrays(input_levels[meters]).items()
                if name not in ("x", "y")
            }
            if not sources:
                msg = f"The {path} r{meters}m dataset holds no arrays"
                raise ValueError(msg)
        else:
            if previous_meters is None:
                msg = (
                    f"The finest {path} level (r{meters}m) is not in the input, "
                    "so there is nothing to derive the coarser levels from"
                )
                raise ValueError(msg)
            factor = meters // previous_meters
            sources = {
                name: _generated_source(member, factor)
                for name, member in source_levels[previous_meters].items()
            }
        source_levels[meters] = sources
        # a coarsened variable keeps its attributes, its short_name written
        # for this level
        variables: dict[str, DataArray] = {
            name: _plan_carried_array(name, member, policy, meters=meters)
            for name, member in sources.items()
        }
        uses_flags = uses_flags or any(
            not {"flag_values", "flag_meanings", "flag_masks"}.isdisjoint(
                variable.attributes.model_dump()
            )
            for variable in variables.values()
        )
        rows, cols = next(iter(variables.values())).shape
        carried = _carried_arrays(input_levels[meters]) if native else {}
        previous_level = None if previous_meters is None else members_out[f"r{previous_meters}m"]
        level_attributes[meters] = _level_spatial_attributes(
            meters=meters, shape=(rows, cols), origin=origin, epsg=epsg
        )
        # the variable names come from the input, so the level is validated here
        members_out[f"r{meters}m"] = AuxiliaryLevel.model_validate(
            {
                "attributes": level_attributes[meters],
                "members": {
                    **variables,
                    "x": _plan_level_coordinate(
                        "x",
                        cols,
                        carried.get("x"),
                        None if previous_level is None else previous_level.members["x"],
                        policy,
                    ),
                    "y": _plan_level_coordinate(
                        "y",
                        rows,
                        carried.get("y"),
                        None if previous_level is None else previous_level.members["y"],
                        policy,
                    ),
                },
            }
        )

        level_shape2d = [rows, cols]
        level_transform = [float(meters), 0.0, origin[0], 0.0, -float(meters), origin[1]]
        entry: LayoutEntry = {
            "asset": f"r{meters}m",
            "spatial:shape": level_shape2d,
            "spatial:transform": level_transform,
        }
        if previous_meters is not None:
            factor = meters // previous_meters
            entry = {
                "asset": f"r{meters}m",
                "derived_from": f"r{previous_meters}m",
                "spatial:shape": level_shape2d,
                "spatial:transform": level_transform,
                "transform": {"scale": [factor, factor], "translation": [0.0, 0.0]},
            }
        layout.append(entry)
        previous_meters = meters

    finest_meters = scale_levels[0]
    group_attributes: MultiscaleGroupAttrs = {
        "multiscales": {
            "layout": layout,
            "resampling_method": "nearest" if uses_flags else "average",
        },
        "proj:code": f"EPSG:{epsg}",
        "spatial:bbox": level_attributes[min(input_levels)]["spatial:bbox"],
        "spatial:dimensions": ["y", "x"],
        "spatial:registration": "pixel",
        "spatial:shape": level_attributes[finest_meters]["spatial:shape"],
        "spatial:transform": [
            float(finest_meters),
            0.0,
            origin[0],
            0.0,
            -float(finest_meters),
            origin[1],
        ],
        "zarr_conventions": [MULTISCALES_CMO, SPATIAL_CMO, PROJ_CMO],
    }
    return AuxiliaryPyramid(attributes=group_attributes, members=members_out)


def _plan_input_dataset(
    group: AnyGroupSpec | None,
    path: str,
    policy: WritePolicy,
    coordinate_values: CoordinateValues | None,
    tile: _TileGeoreferencing | None,
) -> CarriedDataset | None:
    """Plan one input dataset (see `_plan_dataset`), if the input holds it."""
    if group is None:
        return None
    return _plan_dataset(group, path, policy, coordinate_values, tile)


def _plan_input_pyramid(
    group: AnyGroupSpec | None,
    path: str,
    policy: WritePolicy,
    product_proj: tuple[tuple[float, float], int] | None,
) -> AuxiliaryPyramid | None:
    """Plan the auxiliary pyramid at `path` (see `_plan_aux_multiscale`), if the
    input holds its group."""
    if group is None:
        return None
    return _plan_aux_multiscale(group, path, AUX_MULTISCALE_LEVELS[path], policy, product_proj)


def _plan_band_masks(
    group: GroupSpecV3[Mapping[str, object] | BaseModel, BandMaskMembers] | None,
    path: str,
    policy: WritePolicy,
    coordinate_values: CoordinateValues | None,
    tile: _TileGeoreferencing | None,
) -> BandMaskGroup | None:
    """Plan a group of per-band masks: each native resolution it holds, carried."""
    if group is None:
        return None
    members: BandMaskGroupMembers = {}
    r10m = _plan_input_dataset(
        group.members.get("r10m"), f"{path}/r10m", policy, coordinate_values, tile
    )
    if r10m is not None:
        members["r10m"] = r10m
    r20m = _plan_input_dataset(
        group.members.get("r20m"), f"{path}/r20m", policy, coordinate_values, tile
    )
    if r20m is not None:
        members["r20m"] = r20m
    r60m = _plan_input_dataset(
        group.members.get("r60m"), f"{path}/r60m", policy, coordinate_values, tile
    )
    if r60m is not None:
        members["r60m"] = r60m
    if not members:
        return None
    return BandMaskGroup(attributes=_carried_group_attributes(group), members=members)


def _plan_conditions_mask(
    group: Sentinel2ConditionsMaskGroup,
    policy: WritePolicy,
    product_proj: tuple[tuple[float, float], int] | None,
    coordinate_values: CoordinateValues | None,
    tile: _TileGeoreferencing | None,
) -> ConditionsMaskGroup | None:
    """Plan `conditions/mask`: the detector footprints carried, and the
    classifications as pyramids."""
    path = "conditions/mask"
    members: ConditionsMaskGroupMembers = {}
    footprint = _plan_band_masks(
        group.members.get("detector_footprint"),
        f"{path}/detector_footprint",
        policy,
        coordinate_values,
        tile,
    )
    if footprint is not None:
        members["detector_footprint"] = footprint
    l1c = _plan_input_pyramid(
        group.members.get("l1c_classification"), f"{path}/l1c_classification", policy, product_proj
    )
    if l1c is not None:
        members["l1c_classification"] = l1c
    l2a = _plan_input_pyramid(
        group.members.get("l2a_classification"), f"{path}/l2a_classification", policy, product_proj
    )
    if l2a is not None:
        members["l2a_classification"] = l2a
    if not members:
        return None
    return ConditionsMaskGroup(attributes=_carried_group_attributes(group), members=members)


def _plan_meteorology(
    group: Sentinel2MeteorologyGroup | None,
    policy: WritePolicy,
    coordinate_values: CoordinateValues | None,
    tile: _TileGeoreferencing | None,
) -> MeteorologyGroup | None:
    """Plan `conditions/meteorology`: the dataset of each source it holds, carried."""
    if group is None:
        return None
    path = "conditions/meteorology"
    members: MeteorologyGroupMembers = {}
    cams = _plan_input_dataset(
        group.members.get("cams"), f"{path}/cams", policy, coordinate_values, tile
    )
    if cams is not None:
        members["cams"] = cams
    ecmwf = _plan_input_dataset(
        group.members.get("ecmwf"), f"{path}/ecmwf", policy, coordinate_values, tile
    )
    if ecmwf is not None:
        members["ecmwf"] = ecmwf
    if not members:
        return None
    return MeteorologyGroup(attributes=_carried_group_attributes(group), members=members)


def _plan_conditions(
    group: Sentinel2ConditionsGroup,
    policy: WritePolicy,
    product_proj: tuple[tuple[float, float], int] | None,
    coordinate_values: CoordinateValues | None,
    tile: _TileGeoreferencing | None,
) -> ConditionsGroup | None:
    """Plan `conditions`: the geometry grids and the meteorology carried, and
    the masks (see `_plan_conditions_mask`). None when nothing is carried."""
    members: ConditionsGroupMembers = {}
    geometry = _plan_input_dataset(
        group.members["geometry"], GEOMETRY_PATH, policy, coordinate_values, tile
    )
    if geometry is not None:
        members["geometry"] = geometry
    mask = _plan_conditions_mask(
        group.members["mask"], policy, product_proj, coordinate_values, tile
    )
    if mask is not None:
        members["mask"] = mask
    meteorology = _plan_meteorology(
        group.members.get("meteorology"), policy, coordinate_values, tile
    )
    if meteorology is not None:
        members["meteorology"] = meteorology
    if not members:
        return None
    return ConditionsGroup(attributes=_carried_group_attributes(group), members=members)


def _plan_quality(
    group: Sentinel2QualityGroup,
    policy: WritePolicy,
    product_proj: tuple[tuple[float, float], int] | None,
    coordinate_values: CoordinateValues | None,
    tile: _TileGeoreferencing | None,
) -> QualityGroup | None:
    """
    Plan `quality`: the atmosphere and probability pyramids and the per-band
    masks. The quicklook groups are not planned: they duplicate RGB data
    derivable from the reflectance bands (EOPF-Explorer/data-model#81). None
    when nothing is carried.
    """
    members: QualityGroupMembers = {}
    atmosphere = _plan_input_pyramid(
        group.members.get("atmosphere"), "quality/atmosphere", policy, product_proj
    )
    if atmosphere is not None:
        members["atmosphere"] = atmosphere
    probability = _plan_input_pyramid(
        group.members.get("probability"), "quality/probability", policy, product_proj
    )
    if probability is not None:
        members["probability"] = probability
    mask = _plan_band_masks(
        group.members.get("mask"), "quality/mask", policy, coordinate_values, tile
    )
    if mask is not None:
        members["mask"] = mask
    if not members:
        return None
    return QualityGroup(attributes=_carried_group_attributes(group), members=members)


def plan_geozarr(
    root: Sentinel2Root,
    *,
    coordinate_values: CoordinateValues | None = None,
    policy: WritePolicy = DEFAULT_WRITE_POLICY,
) -> Sentinel2GeoZarr:
    """
    Plan the GeoZarr hierarchy to write for a Sentinel-2 product.

    Pure: reads only the validated input model, returns the output tree as a
    `Sentinel2GeoZarr` (a Zarr V3 `GroupSpec`) — `measurements/reflectance` as
    the multiscale pyramid, a `ReflectancePyramid`, and the
    `conditions` and `quality` subtrees carried, as a `ConditionsGroup` and a
    `QualityGroup` (their own multiscale groups planned by
    `AUX_MULTISCALE_LEVELS` as `AuxiliaryPyramid`s, the quicklooks and scalar
    arrays dropped).

    The plan reads metadata only, except where georeferencing must be derived
    from coordinate values: a carried group on a regular geographic grid
    (1-D `latitude` and `longitude` coordinates, no `proj:*` attributes,
    such as the meteorology groups) and the geometry angle grids (x/y nodes,
    in the tile CRS) get their `proj` and `spatial` attributes from the values
    `coordinate_values` looks up, and none without it.

    `policy` sets how the data arrays are chunked, sharded, compressed and
    packed (see `WritePolicy`); the member tree and the attributes other than
    the CF packing do not depend on it.
    """
    reflectance, tile = _plan_reflectance(root, policy)
    members: Sentinel2GeoZarrMembers = {
        "measurements": MeasurementsGroup(attributes={}, members={"reflectance": reflectance}),
    }
    product_proj = _product_proj(root)
    conditions = _plan_conditions(
        root.members["conditions"], policy, product_proj, coordinate_values, tile
    )
    if conditions is not None:
        members["conditions"] = conditions
    quality = _plan_quality(root.members["quality"], policy, product_proj, coordinate_values, tile)
    if quality is not None:
        members["quality"] = quality
    return Sentinel2GeoZarr(attributes={}, members=members)
