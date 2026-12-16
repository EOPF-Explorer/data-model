"""Tests for the spec-level Sentinel-2 GeoZarr plan (`eopf_geozarr.data_api.s2_plan`)."""

from __future__ import annotations

import json
import os
import pathlib
import re
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import xarray as xr
import zarr
from pydantic import ValidationError
from pydantic_zarr.v3 import (
    AnyArraySpec,
    AnyBaseGroupSpec,
    GroupSpec,
    is_array_spec,
    is_base_group_spec,
)
from pyproj import CRS
from zarr.core.metadata import ArrayV3Metadata
from zarr.storage import LocalStore

from eopf_geozarr.conversion.open_source import open_source_datatree
from eopf_geozarr.data_api.s2 import Sentinel2Root
from eopf_geozarr.data_api.s2_plan import (
    AUX_MULTISCALE_LEVELS,
    REFLECTANCE_SCALE_LEVELS,
    AuxiliaryLevel,
    AuxiliaryLevelMembers,
    AuxiliaryPyramid,
    BandMaskGroup,
    CarriedDataset,
    ConditionsGroup,
    ConditionsMaskGroup,
    GridMappingArray,
    QualityGroup,
    ReflectanceLevel,
    ReflectancePyramid,
    Sentinel2GeoZarr,
    WritePolicy,
    load_sentinel2,
    plan_geozarr,
    plan_reflectance,
    product_level,
)
from eopf_geozarr.s2_optimization.s2_converter import convert_s2_optimized
from eopf_geozarr.zarr_io import write_hierarchy

if TYPE_CHECKING:
    from collections.abc import Callable

#: The Zarr V3 metadata documents of four CPM 3 products, the form EODC converts.
_INPUT_DIR = pathlib.Path("tests/_test_data/v3_s2_examples")
_SNAPSHOT_DIR = pathlib.Path("tests/_test_data/optimized_geozarr_examples")
_INPUT_PATHS = sorted(_INPUT_DIR.glob("*.json"))
_L2A_PATH = next(path for path in _INPUT_PATHS if "MSIL2A" in path.stem)
_L1C_PATH = next(path for path in _INPUT_PATHS if "MSIL1C" in path.stem)

#: Write policies that differ from the default in each way the plan models.
_POLICIES = (
    WritePolicy(spatial_chunk=256),
    WritePolicy(spatial_chunk=100),
    WritePolicy(enable_sharding=False, compression_level=7),
    WritePolicy(scale_offset_codec=True),
    WritePolicy(scale_offset_codec=True, enable_sharding=False),
)


def _case_id(value: object) -> str:
    if value is None:
        return "as-is"
    if isinstance(value, pathlib.Path):
        return value.stem[:26]
    if isinstance(value, WritePolicy):
        changed = value.model_dump(exclude_defaults=True)
        return ",".join(f"{key}={item}" for key, item in changed.items()) or "default"
    return str(value)


#: The tile-sized dimensions, shrunk tenfold so that a conversion takes seconds.
_SHRUNK_SIZES = {10980: 1098, 5490: 549, 1830: 183}

#: The spacing of the geometry angle grids, in metres.
_GEOMETRY_SPACING = 5000.0


def _read(path: pathlib.Path) -> dict[str, Any]:
    data = json.loads(path.read_text())
    assert isinstance(data, dict)
    return data


def _planned_root(path: pathlib.Path) -> dict[str, Any]:
    root = Sentinel2Root.model_validate(_read(path))
    return plan_geozarr(root).model_dump(mode="json")


def _snapshot_root(path: pathlib.Path) -> dict[str, Any]:
    snapshot = GroupSpec.model_validate(_read(_SNAPSHOT_DIR / path.name))
    return snapshot.model_dump(mode="json")


def _planned_reflectance(path: pathlib.Path) -> dict[str, Any]:
    return _planned_root(path)["members"]["measurements"]["members"]["reflectance"]


def _shrink(node: dict[str, Any]) -> None:
    """Shrink the tile-sized dimensions of every array under `node`, in place."""
    if "shape" in node:
        node["shape"] = [_SHRUNK_SIZES.get(size, size) for size in node["shape"]]
        configuration = node["chunk_grid"]["configuration"]
        configuration["chunk_shape"] = [
            max(1, min(chunk, size))
            for chunk, size in zip(configuration["chunk_shape"], node["shape"], strict=True)
        ]
    for member in (node.get("members") or {}).values():
        _shrink(member)


def _tile_origin(document: dict[str, Any]) -> tuple[float, float]:
    """The tile's upper-left corner, from the product's `stac_discovery` bbox."""
    bbox = document["attributes"]["stac_discovery"]["properties"]["proj:bbox"]
    return float(bbox[0]), float(bbox[3])


def _fill(group: zarr.Group, origin: tuple[float, float], rng: np.random.Generator) -> None:
    """Give every array under `group` values: coordinates on the tile's grid
    (pixel centres per resolution level, nodes for the geometry grids) and
    random data with nodata patches."""
    x0, y0 = origin
    for path, array in group.members(max_depth=None):
        if not isinstance(array, zarr.Array) or array.ndim == 0:
            continue
        name = path.rsplit("/", 1)[-1]
        kind = array.dtype.kind
        metadata = array.metadata
        is_coordinate = isinstance(metadata, ArrayV3Metadata) and metadata.dimension_names == (
            name,
        )
        if name in ("x", "y") and is_coordinate:
            level = re.search(r"/r(\d+)m/", f"/{path}")
            step = float(level.group(1)) if level else _GEOMETRY_SPACING
            offsets = (np.arange(array.shape[0]) + (0.5 if level else 0.0)) * step
            array[...] = x0 + offsets if name == "x" else y0 - offsets
        elif kind == "f":
            values = rng.random(array.shape).astype(array.dtype) * 100
            values[rng.random(array.shape) < 0.05] = np.nan
            array[...] = values
        elif kind in "ui":
            high = 12 if name == "scl" else min(int(np.iinfo(array.dtype).max), 12000) + 1
            values = rng.integers(0, high, size=array.shape).astype(array.dtype)
            values[rng.random(array.shape) < 0.05] = 0
            array[...] = values
        elif kind == "M":
            array[...] = np.arange(array.size).reshape(array.shape).astype(array.dtype)


def _node(document: dict[str, Any], path: str) -> dict[str, Any]:
    """The member of a hierarchy document at a `/`-separated path."""
    for name in path.split("/"):
        document = document["members"][name]
    return document


def _integer_coordinates(document: dict[str, Any]) -> None:
    """Store every x and y array as int64, without a `_FillValue`."""
    _retype_coordinates(document, "int64", 0)


def _float64_coordinates(document: dict[str, Any]) -> None:
    """Store every x and y array as float64."""
    _retype_coordinates(document, "float64", "NaN")


def _retype_coordinates(node: dict[str, Any], data_type: str, fill_value: object) -> None:
    for name, member in node.get("members", {}).items():
        if member["node_type"] == "array" and name in ("x", "y"):
            member["data_type"], member["fill_value"] = data_type, fill_value
            member["attributes"].pop("dtype", None)
            if data_type.startswith("int"):
                member["attributes"].pop("_FillValue", None)
        elif member["node_type"] == "group":
            _retype_coordinates(member, data_type, fill_value)


def _probabilities_with_eopf_nodata_only(document: dict[str, Any]) -> None:
    """The float probabilities declare their nodata (101) by the EOPF `fill_value` only."""
    for name in ("cld", "snw"):
        _node(document, f"quality/probability/r20m/{name}")["attributes"].pop("_FillValue")


def _probabilities_with_cf_nodata(document: dict[str, Any]) -> None:
    """The float probabilities declare a CF `_FillValue` of 101."""
    for name in ("cld", "snw"):
        attributes = _node(document, f"quality/probability/r20m/{name}")["attributes"]
        attributes["_FillValue"] = "AAAAAABAWUA="


def _masks_with_cf_nodata(document: dict[str, Any]) -> None:
    """Integer masks declare a CF `_FillValue`, so xarray reads them as floats."""
    _node(document, "conditions/mask/detector_footprint/r10m/b02")["attributes"]["_FillValue"] = 0
    _node(document, "quality/mask/r10m/b02")["attributes"]["_FillValue"] = 255
    _node(document, "conditions/mask/l2a_classification/r20m/scl")["attributes"]["_FillValue"] = 0


def _scl_with_flag_attributes(document: dict[str, Any]) -> None:
    """The SCL arrays (r20m and r60m) carry their own flag attributes."""
    for level in ("r20m", "r60m"):
        attributes = _node(document, f"conditions/mask/l2a_classification/{level}/scl")[
            "attributes"
        ]
        attributes["flag_values"] = list(range(12))
        attributes["flag_meanings"] = " ".join(f"class_{value}" for value in range(12))


#: Changes to an L2A product's documents that exercise the converter's rules
#: beyond what the fixtures declare.
_MUTATIONS: dict[str, Callable[[dict[str, Any]], None]] = {
    "integer_coordinates": _integer_coordinates,
    "float64_coordinates": _float64_coordinates,
    "probabilities_with_eopf_nodata_only": _probabilities_with_eopf_nodata_only,
    "probabilities_with_cf_nodata": _probabilities_with_cf_nodata,
    "masks_with_cf_nodata": _masks_with_cf_nodata,
    "scl_with_flag_attributes": _scl_with_flag_attributes,
}


def _product_with_data(
    path: pathlib.Path,
    out_dir: pathlib.Path,
    mutation: Callable[[dict[str, Any]], None] | None = None,
) -> pathlib.Path:
    """
    Write the fixture product at `path`, changed by `mutation`, as a Zarr V3
    store that holds data.

    The fixtures are metadata documents of real products; here their
    tile-sized dimensions are shrunk tenfold and every array gets values.
    """
    document = _read(path)
    if mutation is not None:
        mutation(document)
    _shrink(document)
    store_path = out_dir / "product.zarr"
    write_hierarchy(GroupSpec.model_validate(document), LocalStore(store_path))
    group = zarr.open_group(store_path, mode="r+", zarr_format=3)
    _fill(group, _tile_origin(document), np.random.default_rng(0))
    zarr.consolidate_metadata(group.store, zarr_format=3)
    return store_path


def _tree_coordinates(tree: xr.DataTree) -> Callable[[str], np.ndarray | None]:
    """Look up the stored values of a tree's array at a path, as the plan reads them."""

    def coordinate_values(array_path: str) -> np.ndarray | None:
        group_path, _, name = array_path.rpartition("/")
        node = tree[group_path] if group_path else tree
        if not isinstance(node, xr.DataTree) or name not in node.variables:
            return None
        return np.asarray(node.variables[name].values)

    return coordinate_values


def _alike(
    planned: AnyArraySpec | AnyBaseGroupSpec, written: AnyArraySpec | AnyBaseGroupSpec
) -> bool:
    """Whether two flattened nodes are the same kind and alike (`like`)."""
    if is_array_spec(planned):
        return is_array_spec(written) and planned.like(written)
    return is_base_group_spec(written) and planned.like(written)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize(
    ("path", "policy", "mutation"),
    [
        *((path, WritePolicy(), None) for path in _INPUT_PATHS),
        *((path, policy, None) for policy in _POLICIES for path in (_L2A_PATH, _L1C_PATH)),
        *((_L2A_PATH, WritePolicy(), name) for name in _MUTATIONS),
    ],
    ids=_case_id,
)
def test_plan_matches_the_converter_output(
    path: pathlib.Path, policy: WritePolicy, mutation: str | None, tmp_path: pathlib.Path
) -> None:
    """
    The plan describes the store `convert_s2_optimized` writes. For a CPM 3
    product that holds data, read as a DataTree, every group and array
    document the converter stores below the root equals the planned one — the
    member tree, shapes, data types, fill values, chunk grids, codecs,
    dimension names and attributes, georeferencing included — across
    measurements, conditions and quality, for L1C and L2A, for each way the
    write policy can differ from its default, and for products changed to
    declare their coordinates and nodata in the other ways the converter
    reads (`_MUTATIONS`).

    The root's own attributes are left out: the converter writes them (the
    product metadata and the STAC assets) in its consolidation step, and the
    plan leaves them empty.
    """
    source_path = _product_with_data(
        path, tmp_path, None if mutation is None else _MUTATIONS[mutation]
    )
    output_path = tmp_path / "output.zarr"
    convert_s2_optimized(
        dt_input=open_source_datatree(str(source_path)),
        output_path=str(output_path),
        enable_sharding=policy.enable_sharding,
        spatial_chunk=policy.spatial_chunk,
        compression_level=policy.compression_level,
        scale_offset_codec=policy.scale_offset_codec,
        validate_output=False,
    )
    written = {}
    for document_path in output_path.rglob("zarr.json"):
        document = json.loads(document_path.read_text())
        # the converter consolidates metadata; the plan holds node documents only
        document.pop("consolidated_metadata", None)
        written[str(document_path.relative_to(output_path))] = document

    tree = open_source_datatree(str(source_path))
    plan = plan_geozarr(
        load_sentinel2(tree), coordinate_values=_tree_coordinates(tree), policy=policy
    )

    assert written.keys() == plan.to_stored_metadata_json().keys()
    # the output model describes what the converter stores, root attributes included
    written_nodes = Sentinel2GeoZarr.from_stored_metadata_json(written).to_flat()
    planned_nodes = plan.to_flat()
    # each node below the root ("") compares by the meaning of its document,
    # as `like` judges it, rather than by its JSON spelling
    assert [
        path
        for path, node in planned_nodes.items()
        if path and not _alike(node, written_nodes[path])
    ] == []


@pytest.mark.parametrize("path", _INPUT_PATHS, ids=lambda p: p.stem[:26])
def test_plan_matches_snapshot(path: pathlib.Path) -> None:
    """
    The planned tree reproduces the stored snapshot whole — the member tree,
    every array document (shapes, dtypes, shards, codecs, dimension names)
    and every attribute, georeferencing included, across measurements,
    conditions and quality. The plan is the snapshots' source of truth
    (REGENERATE_SNAPSHOTS=1 rewrites them), and the self-consistency test
    below pins the georeferencing to the product's own metadata.
    """
    planned = _planned_root(path)
    if os.environ.get("REGENERATE_SNAPSHOTS"):
        snapshot_path = _SNAPSHOT_DIR / path.name
        snapshot_path.write_text(json.dumps(planned, indent=2, sort_keys=True) + "\n")
    assert planned == _snapshot_root(path)


@pytest.mark.parametrize("path", _INPUT_PATHS, ids=lambda p: p.stem[:26])
def test_plan_is_the_typed_output_model(path: pathlib.Path) -> None:
    """
    The plan is a `Sentinel2GeoZarr`: the reflectance pyramid holds exactly
    the six scale levels, each a `ReflectanceLevel` with `x`, `y`, its bands
    and a `spatial_ref` grid mapping; the auxiliary pyramids hold the levels
    `AUX_MULTISCALE_LEVELS` lists; `conditions` and `quality` are a
    `ConditionsGroup` and a `QualityGroup`; and the model reads its own dump
    back.
    """
    plan = plan_geozarr(Sentinel2Root.model_validate(_read(path)))
    assert isinstance(plan, Sentinel2GeoZarr)

    reflectance = plan.members["measurements"].members["reflectance"]
    assert isinstance(reflectance, ReflectancePyramid)
    assert set(reflectance.members) == {f"r{meters}m" for meters in REFLECTANCE_SCALE_LEVELS}
    for level in (reflectance.members["r10m"], reflectance.members["r720m"]):
        assert isinstance(level, ReflectanceLevel)
        assert isinstance(level.members["spatial_ref"], GridMappingArray)
        assert level.members["x"].dimension_names == ("x",)
        assert level.members["y"].dimension_names == ("y",)
        band = level.members.get("b02")
        assert band is not None
        assert level.attributes["spatial:shape"] == list(band.shape)

    conditions = plan.members.get("conditions")
    quality = plan.members.get("quality")
    assert isinstance(conditions, ConditionsGroup)
    assert isinstance(quality, QualityGroup)
    assert isinstance(conditions.members.get("geometry"), CarriedDataset)
    mask = conditions.members.get("mask")
    assert isinstance(mask, ConditionsMaskGroup)
    assert isinstance(mask.members.get("detector_footprint"), BandMaskGroup)
    assert isinstance(quality.members.get("mask"), BandMaskGroup)

    for group_path, scale_levels in AUX_MULTISCALE_LEVELS.items():
        pyramid = plan.get_path(group_path)
        if pyramid is None:  # the classification of the other product level
            continue
        assert isinstance(pyramid, AuxiliaryPyramid)
        assert set(pyramid.members) == {f"r{meters}m" for meters in scale_levels}

    dumped = plan.model_dump(mode="json")
    assert Sentinel2GeoZarr.model_validate(dumped).model_dump(mode="json") == dumped


def _planned_level(name: str = "r10m") -> dict[str, Any]:
    """The dump of one planned reflectance level of the L2A fixture."""
    level: dict[str, Any] = _planned_reflectance(_L2A_PATH)["members"][name]
    return level


def test_reflectance_level_refuses_an_unknown_member() -> None:
    """A level holds only coordinates, a grid mapping and known bands."""
    level = _planned_level()
    level["members"]["b99"] = level["members"]["b02"]
    with pytest.raises(ValidationError, match="b99"):
        ReflectanceLevel.model_validate(level)


@pytest.mark.parametrize("missing", ["x", "y", "spatial_ref"])
def test_reflectance_level_requires_coordinates_and_grid_mapping(missing: str) -> None:
    """A level without `x`, `y` or `spatial_ref` is refused."""
    level = _planned_level()
    del level["members"][missing]
    with pytest.raises(ValidationError, match=missing):
        ReflectanceLevel.model_validate(level)


def test_reflectance_level_refuses_an_unknown_attribute() -> None:
    """A level's attributes are exactly the spatial and proj convention keys."""
    level = _planned_level()
    level["attributes"]["spatial:extra"] = 1
    with pytest.raises(ValidationError, match="spatial:extra"):
        ReflectanceLevel.model_validate(level)


def test_reflectance_pyramid_requires_every_level() -> None:
    """A pyramid missing one of the six scale levels is refused."""
    pyramid = _planned_reflectance(_L2A_PATH)
    del pyramid["members"]["r720m"]
    with pytest.raises(ValidationError, match="r720m"):
        ReflectancePyramid.model_validate(pyramid)


def test_plan_refuses_an_extra_root_member() -> None:
    """The planned root holds only `measurements`, `conditions` and `quality`."""
    root = _planned_root(_L2A_PATH)
    root["members"]["extra"] = root["members"]["measurements"]
    with pytest.raises(ValidationError, match="extra"):
        Sentinel2GeoZarr.model_validate(root)


def test_plan_refuses_an_unknown_conditions_member() -> None:
    """`conditions` holds only `geometry`, `mask` and `meteorology`."""
    root = _planned_root(_L2A_PATH)
    conditions = root["members"]["conditions"]
    conditions["members"]["extra"] = conditions["members"]["geometry"]
    with pytest.raises(ValidationError, match="extra"):
        Sentinel2GeoZarr.model_validate(root)


def test_output_model_refuses_a_pyramid_level_without_a_coordinate() -> None:
    """The root model checks the pyramids under `quality`: a level of
    `quality/atmosphere` without its `x` array is refused."""
    root = _planned_root(_L2A_PATH)
    del root["members"]["quality"]["members"]["atmosphere"]["members"]["r10m"]["members"]["x"]
    with pytest.raises(ValidationError, match="atmosphere"):
        Sentinel2GeoZarr.model_validate(root)


def _planned_atmosphere() -> dict[str, Any]:
    """The dump of the planned `quality/atmosphere` pyramid of the L2A fixture."""
    pyramid: dict[str, Any] = _planned_root(_L2A_PATH)["members"]["quality"]["members"][
        "atmosphere"
    ]
    return pyramid


@pytest.mark.parametrize("missing", sorted(AuxiliaryLevelMembers.__required_keys__))
def test_auxiliary_level_requires_its_fixed_members(missing: str) -> None:
    """An auxiliary pyramid level without one of its fixed members is refused."""
    level = _planned_atmosphere()["members"]["r10m"]
    del level["members"][missing]
    with pytest.raises(ValidationError, match=missing):
        AuxiliaryLevel.model_validate(level)


def test_auxiliary_pyramid_refuses_a_member_that_is_not_a_level() -> None:
    """Every member of an auxiliary pyramid is a level group."""
    pyramid = _planned_atmosphere()
    pyramid["members"]["r10m"] = pyramid["members"]["r10m"]["members"]["x"]
    with pytest.raises(ValidationError, match="r10m"):
        AuxiliaryPyramid.model_validate(pyramid)


def test_pyramid_refuses_an_unknown_layout_key() -> None:
    """A multiscales layout entry holds only the keys the converter writes."""
    pyramid = _planned_reflectance(_L2A_PATH)
    pyramid["attributes"]["multiscales"]["layout"][0]["extra"] = 1
    with pytest.raises(ValidationError, match="extra"):
        ReflectancePyramid.model_validate(pyramid)


def _tile_epsg(document: dict[str, Any]) -> int:
    """The EPSG code the product declares in its `stac_discovery` properties."""
    code = document["attributes"]["stac_discovery"]["properties"]["proj:code"]
    return int(code.removeprefix("EPSG:"))


@pytest.mark.parametrize("path", _INPUT_PATHS, ids=lambda p: p.stem[:26])
def test_plan_georeferencing_is_self_consistent(path: pathlib.Path) -> None:
    """
    Every planned level's spatial attributes derive from the product's own
    georeferencing, which CPM 3 products declare in `stac_discovery`: the
    transform is the level resolution over the tile's upper-left corner, the
    bbox is the transform applied to the level shape, and the grid-mapping
    array holds the tile CRS.
    """
    document = _read(path)
    x0, y0 = _tile_origin(document)
    epsg = _tile_epsg(document)
    planned = plan_geozarr(Sentinel2Root.model_validate(document)).model_dump(mode="json")
    reflectance = planned["members"]["measurements"]["members"]["reflectance"]

    for name, level in reflectance["members"].items():
        meters = float(name[1:-1])
        attributes = level["attributes"]
        assert attributes["proj:code"] == f"EPSG:{epsg}"
        assert attributes["spatial:transform"] == [meters, 0.0, x0, 0.0, -meters, y0]
        rows, cols = level["members"]["y"]["shape"][0], level["members"]["x"]["shape"][0]
        assert attributes["spatial:bbox"] == [x0, y0 - rows * meters, x0 + cols * meters, y0]
        crs = CRS.from_wkt(level["members"]["spatial_ref"]["attributes"]["crs_wkt"])
        assert crs.to_epsg() == epsg


def test_load_sentinel2_keeps_the_model(tmp_path: pathlib.Path) -> None:
    """
    `load_sentinel2` reads a Zarr V3 store, or the DataTree xarray opens from
    it, into the validated input model, and the plan built from either equals
    the plan built from the source document.
    """
    path = _INPUT_PATHS[0]
    document = _read(path)
    store_path = tmp_path / "s2.zarr"
    write_hierarchy(GroupSpec.model_validate(document), LocalStore(store_path))
    expected = plan_geozarr(Sentinel2Root.model_validate(document))

    from_store = load_sentinel2(zarr.open_group(store_path, mode="r", zarr_format=3))
    from_tree = load_sentinel2(open_source_datatree(str(store_path)))
    assert isinstance(from_store, Sentinel2Root)
    assert isinstance(from_tree, Sentinel2Root)
    assert plan_geozarr(from_store) == expected
    assert plan_geozarr(from_tree) == expected


def test_load_sentinel2_refuses_non_s2(tmp_path: pathlib.Path) -> None:
    """
    A store that is not a Sentinel-2 product is refused with a ValidationError:
    here a Sentinel-1 product, which nests the same three groups under its
    polarization groups.
    """
    s1_path = next(pathlib.Path("tests/_test_data/s1_grdh_examples").glob("*.json"))
    store_path = tmp_path / "s1.zarr"
    write_hierarchy(GroupSpec.model_validate(_read(s1_path)), LocalStore(store_path))
    with pytest.raises(ValidationError):
        load_sentinel2(zarr.open_group(store_path, mode="r", zarr_format=3))


def test_plan_keeps_the_source_scl_flags() -> None:
    """The SCL flag attributes the product declares win over the converter's
    table (EOPF-Explorer/data-model#389); the table fills the ones it lacks."""
    document = _read(_L2A_PATH)
    _scl_with_flag_attributes(document)
    source = _node(document, "conditions/mask/l2a_classification/r20m/scl")["attributes"]
    planned = plan_geozarr(Sentinel2Root.model_validate(document)).model_dump(mode="json")
    classification = planned["members"]["conditions"]["members"]["mask"]["members"][
        "l2a_classification"
    ]
    for level in classification["members"].values():
        attributes = level["members"]["scl"]["attributes"]
        assert attributes["flag_values"] == source["flag_values"]
        assert attributes["flag_meanings"] == source["flag_meanings"]


_PRODUCT_LEVEL_CASES: list[tuple[str, dict[str, Any], str]] = [
    ("L1C product:type", {"properties": {"product:type": "S02MSIL1C"}}, "L1C"),
    ("L2A product:type", {"properties": {"product:type": "S02MSIL2A"}}, "L2A"),
    ("L2A id only", {"id": "S02MSIL2A_20260716T100601_00000_C0022_TC0F"}, "L2A"),
    ("V2 L1C id only", {"id": "S2B_MSIL1C_20250113T103309_N0511_R108_T32TLQ"}, "L1C"),
    # the trailing hex code of a CPM id can end in "2A"; it is not the level
    ("L1C id ending in 2A", {"id": "S02MSIL1C_20260721T102041_00000_A0065_T12A"}, "L1C"),
    (
        "product:type before id",
        {"id": "S02MSIL2A_x", "properties": {"product:type": "S02MSIL1C"}},
        "L1C",
    ),
]


@pytest.mark.parametrize(
    ("stac", "expected"),
    [case[1:] for case in _PRODUCT_LEVEL_CASES],
    ids=[case[0] for case in _PRODUCT_LEVEL_CASES],
)
def test_product_level(stac: dict[str, Any], expected: str) -> None:
    """The level comes from `product:type`, else from the start of the STAC id."""
    document = _read(_INPUT_PATHS[0])
    document["attributes"]["stac_discovery"] = stac
    assert product_level(Sentinel2Root.model_validate(document)) == expected


def test_product_level_requires_stac_discovery_evidence() -> None:
    """A product whose stac_discovery names no L1C/L2A level is refused."""
    path = _INPUT_PATHS[0]
    document = _read(path)
    document["attributes"]["stac_discovery"] = {"id": "mystery", "properties": {}}
    root = Sentinel2Root.model_validate(document)
    with pytest.raises(ValueError, match="names no known product type"):
        product_level(root)


def test_product_level_refuses_another_product_type() -> None:
    """A product whose stac_discovery names a non-S2 product type is refused."""
    document = _read(_INPUT_PATHS[0])
    document["attributes"]["stac_discovery"] = {
        "id": "S02MSIL2A_x",
        "properties": {"product:type": "S03OLCEFR"},
    }
    root = Sentinel2Root.model_validate(document)
    with pytest.raises(ValueError, match="names product type EFR"):
        product_level(root)


def _array_document(
    shape: tuple[int, ...], data_type: str | dict[str, Any], dimension_names: tuple[str, ...]
) -> dict[str, Any]:
    """A Zarr V3 array document of one chunk, with no attributes."""
    return {
        "zarr_format": 3,
        "node_type": "array",
        "shape": list(shape),
        "data_type": data_type,
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": list(shape)}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": 0,
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "dimension_names": list(dimension_names),
        "attributes": {},
    }


def test_input_refuses_an_array_beside_the_footprint_levels() -> None:
    """The detector footprints hold resolution datasets only: an array next to
    them is refused when the product is read, not dropped from the plan."""
    document = _read(_INPUT_PATHS[0])
    footprint = document["members"]["conditions"]["members"]["mask"]["members"][
        "detector_footprint"
    ]
    footprint["members"]["extra"] = _array_document((4, 4), "uint16", ("y", "x"))
    with pytest.raises(ValidationError, match="extra"):
        Sentinel2Root.model_validate(document)


def test_input_refuses_a_group_where_geometry_holds_an_array() -> None:
    """The members of `conditions/geometry` are arrays."""
    document = _read(_INPUT_PATHS[0])
    geometry = document["members"]["conditions"]["members"]["geometry"]
    geometry["members"]["sun_angles"] = {
        "zarr_format": 3,
        "node_type": "group",
        "attributes": {},
        "members": {},
    }
    with pytest.raises(ValidationError, match="sun_angles"):
        Sentinel2Root.model_validate(document)


def test_plan_carries_a_datetime_array() -> None:
    """A carried datetime array keeps its Zarr V3 data type, `numpy.datetime64`
    with its unit, which the GeoZarr scope claims."""
    document = _read(_INPUT_PATHS[0])
    datetime64 = {"name": "numpy.datetime64", "configuration": {"unit": "ns", "scale_factor": 1}}
    observed = {**_array_document((3,), datetime64, ("observed",)), "fill_value": "NaT"}
    document["members"]["conditions"]["members"]["meteorology"] = {
        "zarr_format": 3,
        "node_type": "group",
        "attributes": {},
        "members": {
            "cams": {
                "zarr_format": 3,
                "node_type": "group",
                "attributes": {},
                "members": {"observed": observed},
            }
        },
    }
    plan = plan_geozarr(Sentinel2Root.model_validate(document))
    planned = plan.get_path("conditions/meteorology/cams/observed")
    assert planned is not None
    dumped = planned.model_dump(mode="json")
    assert dumped["data_type"] == datetime64
    assert dumped["dimension_names"] == ["observed"]


def test_plan_georeferences_the_geometry_grids_at_their_nodes() -> None:
    """
    `conditions/geometry` declares the tile CRS (EOPF-Explorer/data-model#346).
    The angle grids are node-registered: `(x[0], y[0])` is the tile's
    upper-left corner, so the transform starts there and is not moved by a
    half cell. Arrays without the (y, x) dimensions get no grid mapping.
    """
    document = _read(_INPUT_PATHS[0])
    size, step, ulx, uly = 23, 5000.0, 600000.0, 7800000.0
    values = {
        "conditions/geometry/x": ulx + step * np.arange(size),
        "conditions/geometry/y": uly - step * np.arange(size),
    }
    root = Sentinel2Root.model_validate(document)
    planned = plan_geozarr(root, coordinate_values=values.get).model_dump(mode="json")
    geometry = planned["members"]["conditions"]["members"]["geometry"]
    attrs = geometry["attributes"]
    assert attrs["proj:code"] == f"EPSG:{_tile_epsg(document)}"
    assert attrs["spatial:dimensions"] == ["y", "x"]
    assert attrs["spatial:registration"] == "node"
    assert attrs["spatial:shape"] == [size, size]
    assert attrs["spatial:transform"] == [step, 0.0, ulx, 0.0, -step, uly]
    assert attrs["spatial:bbox"] == [ulx, uly - step * (size - 1), ulx + step * (size - 1), uly]
    arrays = geometry["members"]
    assert "spatial_ref" in arrays
    assert arrays["sun_angles"]["attributes"]["grid_mapping"] == "spatial_ref"
    assert arrays["viewing_incidence_angles"]["attributes"]["grid_mapping"] == "spatial_ref"
    assert "grid_mapping" not in arrays["mean_sun_angles"]["attributes"]
    assert "grid_mapping" not in arrays["mean_viewing_incidence_angles"]["attributes"]


def test_plan_carries_an_irregular_geometry_grid_without_georeferencing() -> None:
    """A geometry grid no transform describes is carried as it was, not refused."""
    root = Sentinel2Root.model_validate(_read(_INPUT_PATHS[0]))
    values = {
        "conditions/geometry/x": np.array([0.0, 1.0, 5.0, *range(6, 26)]),
        "conditions/geometry/y": np.arange(23.0),
    }
    planned = plan_geozarr(root, coordinate_values=values.get).model_dump(mode="json")
    geometry = planned["members"]["conditions"]["members"]["geometry"]
    assert "proj:code" not in geometry["attributes"]
    assert "spatial_ref" not in geometry["members"]


def test_plan_georeferences_the_masks_from_the_tile() -> None:
    """
    The mask arrays of CPM 3 products carry no proj attributes. A
    detector-footprint level declares the tile CRS, pixel-registered at its
    resolution from the tile origin (EOPF-Explorer/data-model#346), and every
    (y, x) mask array, in the footprints and in the classification pyramid,
    references the level's grid mapping.
    """
    document = _read(_L2A_PATH)
    planned = plan_geozarr(Sentinel2Root.model_validate(document)).model_dump(mode="json")
    mask = planned["members"]["conditions"]["members"]["mask"]["members"]
    footprint = mask["detector_footprint"]["members"]["r60m"]
    reflectance = planned["members"]["measurements"]["members"]["reflectance"]["members"]
    assert footprint["attributes"]["proj:code"] == f"EPSG:{_tile_epsg(document)}"
    assert footprint["attributes"]["spatial:registration"] == "pixel"
    assert (
        footprint["attributes"]["spatial:transform"]
        == reflectance["r60m"]["attributes"]["spatial:transform"]
    )
    for level in (footprint, *mask["l2a_classification"]["members"].values()):
        for name, array in level["members"].items():
            if array.get("dimension_names") == ["y", "x"]:
                assert array["attributes"]["grid_mapping"] == "spatial_ref", name


@pytest.mark.parametrize(
    "path", [p for p in _INPUT_PATHS if "MSIL2A" in p.name], ids=lambda p: p.stem[:26]
)
def test_plan_builds_the_atmosphere_pyramid(path: pathlib.Path) -> None:
    """
    `quality/atmosphere` (aot, wvp) gets a pyramid like the reflectance bands
    (EOPF-Explorer/data-model#343): native r10m/r20m/r60m levels reused,
    r120m/r360m/r720m coarsened, and all six in the `multiscales` layout.
    """
    planned = _planned_root(path)
    atmosphere = planned["members"]["quality"]["members"]["atmosphere"]
    multiscales = atmosphere["attributes"]["multiscales"]
    levels = ["r10m", "r20m", "r60m", "r120m", "r360m", "r720m"]
    assert [entry["asset"] for entry in multiscales["layout"]] == levels
    assert multiscales["resampling_method"] == "average"
    for level in levels:
        assert {"aot", "wvp"} <= set(atmosphere["members"][level]["members"]), level


def test_plan_reflectance_requires_product_georeferencing() -> None:
    """A product whose bands carry no proj attributes and whose stac_discovery
    declares none is refused with a ValueError, not a KeyError."""
    path = _INPUT_PATHS[0]
    document = _read(path)
    reflectance = document["members"]["measurements"]["members"]["reflectance"]
    for level in reflectance["members"].values():
        for member in level["members"].values():
            for key in ("proj:transform", "proj:epsg", "proj:wkt2"):
                member["attributes"].pop(key, None)
    document["attributes"]["stac_discovery"].get("properties", {}).pop("proj:bbox", None)
    root = Sentinel2Root.model_validate(document)
    with pytest.raises(ValueError, match="proj"):
        plan_reflectance(root)


def test_plan_reflectance_requires_a_resolution_dataset() -> None:
    """A reflectance group with none of the known resolution datasets is refused."""
    path = _INPUT_PATHS[0]
    document = _read(path)
    document["members"]["measurements"]["members"]["reflectance"]["members"] = {}
    root = Sentinel2Root.model_validate(document)
    with pytest.raises(ValueError, match="resolution datasets"):
        plan_reflectance(root)


@pytest.mark.parametrize("spatial_chunk", [0, -256])
def test_write_policy_refuses_a_non_positive_chunk(spatial_chunk: int) -> None:
    """A chunk edge length must be positive."""
    with pytest.raises(ValidationError, match="spatial_chunk"):
        WritePolicy(spatial_chunk=spatial_chunk)


@pytest.mark.parametrize("compression_level", [-1, 10])
def test_write_policy_refuses_a_compression_level_blosc_lacks(compression_level: int) -> None:
    """Blosc compression levels run from 0 to 9."""
    with pytest.raises(ValidationError, match="compression_level"):
        WritePolicy(compression_level=compression_level)


def test_write_policy_refuses_an_unknown_option() -> None:
    """A misspelt option is an error, not a silently ignored default."""
    with pytest.raises(ValidationError, match="enable_shards"):
        WritePolicy.model_validate({"enable_shards": False})
