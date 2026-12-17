"""
Tests for the plan-driven writer (`eopf_geozarr.data_api.s2_write`).

`write_geozarr` replaced the DataTree-based writer after reproducing its
stores byte for byte, file by file, on these fixtures (the parity test lived
here until that writer was removed). These tests pin what the writer
guarantees on its own: the stored documents are exactly the plan, and the
chunk data follows the copy / inject / coarsen semantics, checked against
independently formulated references.
"""

from __future__ import annotations

import hashlib
import json
import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import xarray as xr
import zarr
from pydantic_zarr.v3 import GroupSpec as GroupSpecV3
from zarr.core.metadata import ArrayV3Metadata
from zarr.storage import MemoryStore

from eopf_geozarr.data_api.s2_plan import WritePolicy, load_sentinel2
from eopf_geozarr.data_api.s2_write import (
    DataTreeSourceReader,
    ZarrSourceReader,
    _coarsen,
    _fill_carried_array,
    write_geozarr,
)
from eopf_geozarr.zarr_io import read_documents

from ..conftest import (
    create_zarrv2_group_from_json,
    create_zarrv3_group_from_json,
    get_stem,
    s2_example_json_paths,
    v3_s2_example_json_paths,
)

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable

    from pydantic_zarr.v3 import AnyGroupSpec

#: The four CPM 3 products, in a stable order.
_SOURCE_PATHS = sorted(v3_s2_example_json_paths)

# The footprint the seeded coordinates span. The CPM 3 fixtures hold no
# coordinate values and no per-array georeferencing, so the seed makes them up.
_TILE_X_MIN = 300000.0
_TILE_Y_MAX = 5000040.0
_TILE_EXTENT = 109800.0

#: Arrays at most this many elements get deterministic test data, so the
#: resampling arithmetic is exercised on values, not only on nodata fill.
_PATTERN_MAX_ELEMENTS = 1830 * 1830

#: Larger arrays seeded anyway: the scene classification and one finest band,
#: so the window-centre subsampling and the band injection are exercised on
#: real values.
_PATTERNED_PATHS = (
    "conditions/mask/l2a_classification/r20m/scl",
    "conditions/mask/l1c_classification/r60m/b00",
    "measurements/reflectance/r10m/b08",
    "quality/probability/r20m/cld",
)

#: The L2A product used for the value-semantics checks.
_L2A_PATH = next(path for path in _SOURCE_PATHS if "MSIL2A" in path.stem)


def _walk_groups(group: zarr.Group, prefix: str = "") -> list[tuple[str, zarr.Group]]:
    found: list[tuple[str, zarr.Group]] = [(prefix, group)]
    for name, subgroup in group.groups():
        found.extend(_walk_groups(subgroup, f"{prefix}{name}/"))
    return found


def _pattern(shape: tuple[int, ...], dtype: np.dtype) -> np.ndarray:
    """
    Deterministic 2-D test values, with occasional nodata: zeros for integers
    (the fill the bands declare), NaN for floats.
    """
    modulus = 999 if np.issubdtype(dtype, np.floating) else min(999, int(np.iinfo(dtype).max))
    rows = np.arange(shape[0], dtype="uint16")[:, None]
    cols = np.arange(shape[1], dtype="uint16")[None, :]
    values = (rows * np.uint16(7) + cols) % np.uint16(modulus)
    if np.issubdtype(dtype, np.floating):
        return np.where(values == 0, np.nan, values / 10).astype(dtype)
    return values.astype(dtype)


def _seed_input_store(group: zarr.Group) -> None:
    """Give the metadata-only fixture store coordinates and array values.

    Coordinates are the pixel centres of the tile footprint above, at each
    grid's own resolution. They are recreated as float64 so that the centres
    are stored exactly; the float32 coordinates the fixtures declare are
    covered by the plan's converter comparison. Latitude/longitude, which
    only the Zarr V2 fixtures hold, form a regular geographic grid, and
    selected arrays get deterministic values.
    """
    patterned = set(_PATTERNED_PATHS)
    for group_path, subgroup in _walk_groups(group):
        for name, array in subgroup.arrays():
            path = f"{group_path}{name}"
            if name in ("x", "y") and array.ndim == 1:
                centers = np.arange(array.shape[0]) + 0.5
                res = _TILE_EXTENT / array.shape[0]
                values = _TILE_X_MIN + centers * res if name == "x" else _TILE_Y_MAX - centers * res
                attributes = dict(array.attrs)
                dimension_names = None
                if isinstance(array.metadata, ArrayV3Metadata):
                    # the CF fill and the EOPF dtype describe the float64 replacement
                    attributes["_FillValue"] = "AAAAAAAA+H8="
                    attributes["dtype"] = "<f8"
                    dimension_names = array.metadata.dimension_names
                replacement = zarr.create_array(
                    group.store,
                    name=path,
                    shape=array.shape,
                    dtype="float64",
                    chunks=array.chunks,
                    zarr_format=group.metadata.zarr_format,
                    fill_value=float("nan"),
                    dimension_names=dimension_names,
                    attributes=attributes,
                    overwrite=True,
                )
                replacement[:] = values
            elif name in ("latitude", "longitude") and array.ndim == 1:
                # a regular geographic grid, as the CAMS/ECMWF meteorology
                # groups store it (latitude decreasing), from which the plan
                # derives the groups' georeferencing
                start, stop = (48.0, 46.0) if name == "latitude" else (8.0, 10.0)
                array[...] = np.linspace(start, stop, array.shape[0]).astype(array.dtype)
            elif array.ndim == 2 and np.issubdtype(array.dtype, np.number):
                if array.size <= _PATTERN_MAX_ELEMENTS or path in patterned:
                    array[...] = _pattern(array.shape, array.dtype)


def _written_store(
    source_path: pathlib.Path,
    tmp_path: pathlib.Path,
    policy: WritePolicy | None = None,
    seeded: Callable[[zarr.Group], None] | None = None,
) -> tuple[AnyGroupSpec, zarr.Group, zarr.Group]:
    """
    Seed the fixture store (then change it with `seeded`, if given), write it
    with `write_geozarr`, and open both.
    """
    input_path = create_zarrv3_group_from_json(source_path, tmp_path)
    _seed_input_store(zarr.open_group(input_path, mode="r+", zarr_format=3))
    if seeded is not None:
        seeded(zarr.open_group(input_path, mode="r+", zarr_format=3))
    source = zarr.open_group(input_path, mode="r", zarr_format=3)
    output_path = tmp_path / "planned.zarr"
    plan = write_geozarr(load_sentinel2(source), source, str(output_path), policy or WritePolicy())
    return plan, source, zarr.open_group(output_path, mode="r", use_consolidated=False)


def _reference_block_mean(values: np.ndarray, factor: int, fill: int) -> np.ndarray:
    """The converter's masked block mean, formulated independently (nanmean)."""
    rows = values.shape[0] // factor * factor
    cols = values.shape[1] // factor * factor
    windows = values[:rows, :cols].reshape(rows // factor, factor, cols // factor, factor)
    masked = np.where(windows == fill, np.nan, windows.astype("float64"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(masked, axis=(1, 3))
    return np.where(np.isnan(mean), fill, np.round(mean)).astype(values.dtype)


def _reference_nan_mean(values: np.ndarray, factor: int) -> np.ndarray:
    """The converter's float block mean, formulated independently: NaN is skipped,
    and a window of nothing but NaN stays NaN."""
    rows = values.shape[0] // factor * factor
    cols = values.shape[1] // factor * factor
    windows = values[:rows, :cols].reshape(rows // factor, factor, cols // factor, factor)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(windows.astype("float64"), axis=(1, 3)).astype(values.dtype)


@pytest.mark.parametrize("source_path", _SOURCE_PATHS, ids=get_stem)
def test_write_geozarr_realizes_the_plan(source_path: pathlib.Path, tmp_path: pathlib.Path) -> None:
    """
    The written store holds exactly the planned hierarchy: reading it back
    gives documents equal to the plan, for every group and array.
    """
    plan, _, output = _written_store(source_path, tmp_path)
    observed = GroupSpecV3.from_stored_metadata_json(read_documents(output)).model_dump(mode="json")
    assert observed == plan.model_dump(mode="json")
    # the geometry grid is georeferenced at its nodes from the x/y values the writer
    # read from the source (EOPF-Explorer/data-model#346): the seeded pixel centres
    geometry = observed["members"]["conditions"]["members"]["geometry"]["attributes"]
    res = _TILE_EXTENT / 23
    assert geometry["spatial:registration"] == "node"
    assert geometry["spatial:transform"] == pytest.approx(
        [res, 0.0, _TILE_X_MIN + 0.5 * res, 0.0, -res, _TILE_Y_MAX - 0.5 * res]
    )


def test_write_geozarr_data_semantics(tmp_path: pathlib.Path) -> None:
    """
    The written chunk data follows the writer's semantics, checked on seeded
    values: native arrays are copied, injected bands are the masked block
    mean of the finest input level holding them, generated levels chain from
    the previous level (mean for bands, probabilities and the atmosphere,
    window-centre pixel for the classification), coordinates take window
    means, and no grid-mapping array is written. The mean skips the nodata
    the input declares: 0 for the integer bands and atmosphere arrays, NaN
    for the float32 probabilities of CPM 3.
    """
    _, source, output = _written_store(_L2A_PATH, tmp_path)

    def read(group: zarr.Group, path: str) -> np.ndarray:
        member = group[path]
        assert isinstance(member, zarr.Array)
        return np.asarray(member[...])

    # a native array is copied (b01 r60m is small enough to carry the pattern)
    native = read(output, "measurements/reflectance/r60m/b01")
    np.testing.assert_array_equal(native, read(source, "measurements/reflectance/r60m/b01"))

    # an injected band is the masked block mean of its finest input level
    injected = read(output, "measurements/reflectance/r60m/b08")
    reference = _reference_block_mean(read(source, "measurements/reflectance/r10m/b08"), 6, 0)
    np.testing.assert_array_equal(injected, reference)

    # a generated band level is the masked block mean of the previous level
    generated = read(output, "measurements/reflectance/r120m/b01")
    np.testing.assert_array_equal(generated, _reference_block_mean(native, 2, 0))

    # a generated probability level is the NaN-skipping block mean of the previous
    # level (the reader tests cover the EOPF `fill_value` 101 counting as data)
    previous = read(output, "quality/probability/r20m/cld")
    assert previous.dtype == np.float32
    assert np.isnan(previous).any(), "fixture precondition: the seeded values hold NaN"
    np.testing.assert_array_equal(
        read(output, "quality/probability/r60m/cld"), _reference_nan_mean(previous, 3)
    )

    # a generated atmosphere level is the masked block mean of the previous level:
    # the atmosphere arrays declare the EOPF `fill_value` 0
    previous = read(output, "quality/atmosphere/r60m/aot")
    assert (previous == 0).any(), "fixture precondition: the seeded values hold zeros"
    np.testing.assert_array_equal(
        read(output, "quality/atmosphere/r120m/aot"), _reference_block_mean(previous, 2, 0)
    )

    # a generated classification level takes each window's centre pixel
    scl_native = read(output, "conditions/mask/l2a_classification/r60m/scl")
    scl_generated = read(output, "conditions/mask/l2a_classification/r120m/scl")
    np.testing.assert_array_equal(scl_generated, scl_native[1::2, 1::2])

    # a generated level's coordinates are the window means of the previous level's
    x_native = read(output, "measurements/reflectance/r60m/x")
    x_generated = read(output, "measurements/reflectance/r120m/x")
    np.testing.assert_array_equal(
        x_generated, x_native[: x_generated.shape[0] * 2].reshape(-1, 2).mean(axis=1)
    )

    # no CF grid-mapping array is written: proj:code is the CRS (#352)
    assert "spatial_ref" not in output["measurements/reflectance/r120m"]


def _values(group: zarr.Group, path: str) -> np.ndarray:
    """The values of the array at `path` below the root `group`."""
    return np.asarray(zarr.open_array(group.store, path=path, mode="r")[...])


def _declare_cld_cf_fill(group: zarr.Group) -> None:
    """Make the r20m cloud probability declare the CF `_FillValue` 101, holding it
    in a whole 3x3 window and in one pixel of the next."""
    cld = zarr.open_array(group.store, path="quality/probability/r20m/cld", mode="r+")
    cld.attrs["_FillValue"] = "AAAAAABAWUA="  # float64 101.0, base64
    cld[0:3, 0:3] = 101.0
    cld[0, 3] = 101.0


def test_write_geozarr_skips_a_float_cf_fill(tmp_path: pathlib.Path) -> None:
    """
    A float probability that declares a numeric CF `_FillValue` holds it where
    it is nodata. A generated level's block mean skips it, as the converter's
    mean skips the NaN xarray decodes it to, and an all-nodata window keeps
    it. A DataTree source, decoded or raw, writes the same data as the store.
    """
    _, source, output = _written_store(_L2A_PATH, tmp_path, seeded=_declare_cld_cf_fill)
    previous = _values(source, "quality/probability/r20m/cld")
    masked = np.where(previous == 101.0, np.nan, previous)
    expected = _reference_nan_mean(masked, 3)
    expected[np.isnan(expected)] = 101.0
    generated = _values(output, "quality/probability/r60m/cld")
    assert generated[0, 0] == 101.0
    np.testing.assert_array_equal(generated, expected)

    input_path = tmp_path / (_L2A_PATH.stem + ".zarr")
    for mask_and_scale in (True, False):
        tree = xr.open_datatree(
            str(input_path), engine="zarr", consolidated=False, mask_and_scale=mask_and_scale
        )
        tree_output = tmp_path / f"from_tree_{mask_and_scale}.zarr"
        write_geozarr(load_sentinel2(tree), tree, str(tree_output))
        from_tree = zarr.open_group(tree_output, mode="r", use_consolidated=False)
        np.testing.assert_array_equal(_values(from_tree, "quality/probability/r60m/cld"), expected)


def test_write_geozarr_from_a_zarr_v2_backed_datatree(tmp_path: pathlib.Path) -> None:
    """
    A DataTree read from a Zarr V2 store converts: the tree's view validates
    into the input model, the stored documents are exactly the plan, and a
    native band is copied. The meteorology groups, which only the Zarr V2
    fixtures hold, are georeferenced from the latitude/longitude values the
    writer read from the tree, and lose the source `Conventions` claim (#353).
    """
    v2_path = next(path for path in sorted(s2_example_json_paths) if "MSIL2A" in path.stem)
    input_path = create_zarrv2_group_from_json(v2_path, tmp_path)
    _seed_input_store(zarr.open_group(input_path, mode="r+", zarr_format=2))
    tree = xr.open_datatree(str(input_path), engine="zarr", consolidated=False, chunks={})
    output_path = tmp_path / "planned.zarr"
    plan = write_geozarr(load_sentinel2(tree), tree, str(output_path))
    output = zarr.open_group(output_path, mode="r", use_consolidated=False)
    observed = GroupSpecV3.from_stored_metadata_json(read_documents(output))
    assert observed.model_dump(mode="json") == plan.model_dump(mode="json")
    meteorology = observed.model_dump(mode="json")["members"]["conditions"]["members"][
        "meteorology"
    ]["members"]
    for group in ("cams", "ecmwf"):
        # the seeded 9-point regular grid
        attributes = meteorology[group]["attributes"]
        assert attributes["proj:code"] == "EPSG:4326"
        assert attributes["spatial:transform"] == [0.25, 0.0, 8.0, 0.0, -0.25, 48.0]
        assert "Conventions" not in attributes
    source = zarr.open_group(input_path, mode="r", zarr_format=2)
    np.testing.assert_array_equal(
        _values(output, "measurements/reflectance/r60m/b01"),
        _values(source, "measurements/reflectance/r60m/b01"),
    )


def test_write_geozarr_scale_offset_codec_stores_the_esa_integers(tmp_path: pathlib.Path) -> None:
    """
    Under the scale_offset codec every reflectance band, derived levels
    included, packs to the integers the ESA layout stores: the resampling
    runs on the packed integers, and only the stored form differs. Nodata
    reads as NaN.
    """
    _, _, esa = _written_store(_L2A_PATH, tmp_path / "esa")
    _, _, decoded = _written_store(
        _L2A_PATH, tmp_path / "codec", WritePolicy(scale_offset_codec=True)
    )
    reflectance = esa["measurements/reflectance"]
    assert isinstance(reflectance, zarr.Group)
    bands = [
        f"measurements/reflectance/{level}/{band}"
        for level, group in reflectance.groups()
        for band, member in group.arrays()
        if band.startswith("b")
    ]
    assert len(bands) == 63
    for path in bands:
        packed, codec = esa[path], decoded[path]
        assert isinstance(packed, zarr.Array)
        assert isinstance(codec, zarr.Array)
        assert codec.dtype == np.float32
        integers = np.asarray(packed[...]).astype("int64")
        values = np.asarray(codec[...]).astype("float64")
        np.testing.assert_array_equal(np.isnan(values), integers == 0)
        repacked = np.rint((np.nan_to_num(values, nan=-0.1) + 0.1) * 10000).astype("int64")
        np.testing.assert_array_equal(repacked, integers, err_msg=path)


_COARSEN_CENTRE = np.arange(36, dtype="uint8").reshape(6, 6)


@pytest.mark.parametrize(
    ("data", "factor", "var", "fill", "expected"),
    [
        # classification variables (SCL, the L1C cloud bitmask) take each window's
        # centre pixel; for an even factor, the lower-right of the middle pixels
        (_COARSEN_CENTRE[:4, :4], 2, "scl", 0, _COARSEN_CENTRE[1:4:2, 1:4:2]),
        (_COARSEN_CENTRE, 3, "b00", 0, _COARSEN_CENTRE[1::3, 1::3]),
        # the float block mean skips NaN, and an all-NaN window stays NaN
        (
            np.array([[1.0, 2.0, np.nan, np.nan], [3.0, np.nan, np.nan, np.nan]], "float32"),
            2,
            "b02",
            None,
            np.array([[2.0, np.nan]], "float32"),
        ),
        # a float CF `_FillValue` that is a number stands in for NaN: the mean
        # skips it too, and an all-nodata window keeps it
        (
            np.array([[101.0, 1.0, 101.0, 101.0], [3.0, np.nan, 101.0, np.nan]], "float32"),
            2,
            "cld",
            101.0,
            np.array([[2.0, 101.0]], "float32"),
        ),
        # integers skip the declared nodata, round (not truncate), and keep the
        # fill in an all-nodata window
        (
            np.array([[9, 9, 4, 5], [9, 9, 6, 4]], "uint16"),
            2,
            "b02",
            9,
            np.array([[9, 5]], "uint16"),
        ),
        # an integer array that declares no nodata is averaged whole, zeros included
        (
            np.array([[0, 0, 4, 5], [0, 1, 6, 6]], "uint16"),
            2,
            "b02",
            None,
            np.array([[0, 5]], "uint16"),
        ),
    ],
    ids=[
        "classification-even",
        "classification-odd",
        "float-nan",
        "float-cf-fill",
        "integer-nodata",
        "integer-undeclared",
    ],
)
def test_coarsen(
    data: np.ndarray, factor: int, var: str, fill: float | None, expected: np.ndarray
) -> None:
    """`_coarsen` downsamples with the converter's arithmetic for each kind of
    variable and each nodata declaration."""
    np.testing.assert_array_equal(_coarsen(data, factor, var, fill=fill), expected)


def test_coarsen_refuses_quality_masks() -> None:
    """Quality-mask downsampling is not implemented, so it is refused."""
    data = np.zeros((4, 4), dtype="uint8")
    with pytest.raises(ValueError, match="quality_mask"):
        _coarsen(data, 2, "quality_cirrus", fill=0)


def test_write_geozarr_refuses_a_source_missing_the_planned_arrays(
    tmp_path: pathlib.Path,
) -> None:
    """A source store that lacks a planned array's data is refused."""
    input_path = create_zarrv3_group_from_json(_L2A_PATH, tmp_path)
    input_group = zarr.open_group(input_path, mode="r", zarr_format=3)
    root = load_sentinel2(input_group)
    empty_source = zarr.create_group(tmp_path / "empty.zarr", zarr_format=3)
    with pytest.raises(ValueError, match="input source"):
        write_geozarr(root, empty_source, str(tmp_path / "out.zarr"))


def test_write_geozarr_refuses_values_that_do_not_cast_safely(tmp_path: pathlib.Path) -> None:
    """A band whose input data type does not cast safely to the planned one
    (float32 reflectance, planned as uint16) is refused, not cast silently."""
    document = json.loads(_L2A_PATH.read_text())
    reflectance = document["members"]["measurements"]["members"]["reflectance"]
    reflectance["members"]["r10m"]["members"]["b02"]["data_type"] = "float32"
    document_path = tmp_path / _L2A_PATH.name
    document_path.write_text(json.dumps(document))
    input_path = create_zarrv3_group_from_json(document_path, tmp_path)
    _seed_input_store(zarr.open_group(input_path, mode="r+", zarr_format=3))
    source = zarr.open_group(input_path, mode="r", zarr_format=3)
    with pytest.raises(ValueError, match="does not cast safely"):
        write_geozarr(load_sentinel2(source), source, str(tmp_path / "out.zarr"))


def test_write_geozarr_refuses_an_output_that_differs_from_the_plan(
    tmp_path: pathlib.Path,
) -> None:
    """An output location that already holds a different hierarchy is refused
    with an error that says to remove it."""
    input_path = create_zarrv3_group_from_json(_L2A_PATH, tmp_path)
    _seed_input_store(zarr.open_group(input_path, mode="r+", zarr_format=3))
    source = zarr.open_group(input_path, mode="r", zarr_format=3)
    output_path = tmp_path / "out.zarr"
    zarr.create_group(output_path, attributes={"written": "before"})
    with pytest.raises(FileExistsError, match="remove it before converting"):
        write_geozarr(load_sentinel2(source), source, str(output_path))


def test_write_geozarr_rewrites_an_output_that_holds_the_plan(tmp_path: pathlib.Path) -> None:
    """An output location that already holds exactly the planned hierarchy (a
    rerun into the same output) is reused, and the store it ends with equals a
    fresh write."""
    _written_store(_L2A_PATH, tmp_path)
    output_path = tmp_path / "planned.zarr"
    reference = _store_contents(output_path)
    source = zarr.open_group(tmp_path / (_L2A_PATH.stem + ".zarr"), mode="r", zarr_format=3)
    write_geozarr(load_sentinel2(source), source, str(output_path))
    assert _store_contents(output_path) == reference


def _store_contents(path: pathlib.Path) -> dict[str, object]:
    """Every file of a store: metadata documents as parsed JSON (their key
    order is not semantic), chunk files as content digests."""
    contents: dict[str, object] = {}
    for file in sorted(path.rglob("*")):
        if not file.is_file():
            continue
        relative = str(file.relative_to(path))
        if file.name in ("zarr.json", ".zattrs", ".zgroup", ".zarray", ".zmetadata"):
            contents[relative] = json.loads(file.read_text())
        else:
            contents[relative] = hashlib.sha256(file.read_bytes()).hexdigest()
    return contents


@pytest.mark.parametrize("source_path", _SOURCE_PATHS, ids=get_stem)
def test_write_geozarr_from_a_datatree_matches_the_store_write(
    source_path: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """
    A DataTree source produces the same store as the Zarr-store source, chunk
    for chunk: the tree's GroupSpec-shaped view validates into the same input
    model, and the tree reader feeds the writer the same values — whether the
    tree holds the raw packed values (`mask_and_scale=False`) or the decoded
    ones, which the reader re-encodes as xarray's own writer would.
    """
    input_path = create_zarrv3_group_from_json(source_path, tmp_path)
    _seed_input_store(zarr.open_group(input_path, mode="r+", zarr_format=3))
    source = zarr.open_group(input_path, mode="r", zarr_format=3)
    store_output = tmp_path / "from_store.zarr"
    write_geozarr(load_sentinel2(source), source, str(store_output))
    reference = _store_contents(store_output)

    for mask_and_scale in (False, True):
        tree = xr.open_datatree(
            str(input_path),
            engine="zarr",
            chunks={},
            consolidated=False,
            mask_and_scale=mask_and_scale,
            decode_coords="all",
        )
        tree_output = tmp_path / f"from_tree_{mask_and_scale}.zarr"
        write_geozarr(load_sentinel2(tree), tree, str(tree_output))
        assert _store_contents(tree_output) == reference, f"{mask_and_scale=}"


class _LabelSource:
    """A `SourceReader` holding one bytes label array, as native products do."""

    def __init__(self, values: np.ndarray) -> None:
        self._values = values

    def values(self, path: str) -> np.ndarray | None:
        return self._values if path == "conditions/geometry/band" else None

    def nodata(self, path: str) -> float | None:
        return None

    def is_group(self, path: str) -> bool:
        return False

    def group_names(self, path: str) -> tuple[str, ...]:
        return ()


def test_fill_decodes_bytes_labels_into_a_string_array() -> None:
    """
    A bytes (`S`) label array, which the plan stores as the `string` data type
    (#356), is written decoded as ASCII: it reads back as the label strings.
    """
    output = zarr.open_group(MemoryStore(), mode="w", zarr_format=3)
    output.require_group("conditions/geometry").create_array(
        "band", shape=(3,), dtype=np.dtypes.StringDType(), fill_value=""
    )
    labels = np.array([b"b02", b"b03", b"b8a"], dtype="S3")
    _fill_carried_array(_LabelSource(labels), output, "conditions/geometry/band")
    band = output["conditions/geometry/band"]
    assert isinstance(band, zarr.Array)
    assert np.asarray(band[:]).tolist() == ["b02", "b03", "b8a"]


@pytest.mark.parametrize(
    ("dtype", "attributes", "expected"),
    [
        ("uint8", {"_FillValue": 255}, 255),
        ("uint8", {"fill_value": 0}, 0),
        ("uint8", {"_FillValue": 255, "fill_value": 0}, 255),
        ("uint8", {}, None),
        ("uint8", {"fill_value": "NaN"}, None),
        ("uint8", {"fill_value": "0"}, 0),
        # float64 101.0 and NaN, base64-encoded as xarray stores a float `_FillValue`
        ("float32", {"_FillValue": "AAAAAABAWUA="}, 101.0),
        ("float32", {"_FillValue": "AAAAAAAA+H8=", "fill_value": 101}, None),
        ("float32", {"fill_value": 101}, None),
        ("float32", {}, None),
    ],
    ids=[
        "integer-cf-attribute",
        "integer-eopf-attribute",
        "integer-cf-before-eopf",
        "integer-undeclared",
        "integer-not-a-number",
        "integer-string",
        "float-cf-attribute",
        "float-cf-nan",
        "float-eopf-attribute-only",
        "float-undeclared",
    ],
)
def test_source_readers_report_the_declared_nodata(
    dtype: str, attributes: dict[str, Any], expected: float | None, tmp_path: pathlib.Path
) -> None:
    """
    Both source readers report the nodata an input array declares, for a tree
    opened decoded or raw. For an integer array it is the CF `_FillValue`,
    then the EOPF `fill_value` attribute, the first that reads as an integer
    (an integer string does, as the plan reads it). For a float array it is the CF
    `_FillValue` alone, unless NaN: the converter skips only what xarray
    decodes to NaN. A Zarr V3 array's own `fill_value` is not a declaration,
    because xarray does not read it as `_FillValue`.
    """
    store_path = tmp_path / "source.zarr"
    group = zarr.open_group(store_path, mode="w", zarr_format=3)
    group.create_array(
        "level/var", shape=(2, 2), dtype=dtype, fill_value=7, dimension_names=["y", "x"]
    ).attrs.update(attributes)
    assert ZarrSourceReader(group).nodata("level/var") == expected

    for mask_and_scale in (True, False):
        tree = xr.open_datatree(
            str(store_path), engine="zarr", consolidated=False, mask_and_scale=mask_and_scale
        )
        assert DataTreeSourceReader(tree).nodata("level/var") == expected, f"{mask_and_scale=}"


def test_tree_reader_reads_a_zarr_v2_fill_value_as_nodata(tmp_path: pathlib.Path) -> None:
    """For a tree read from a Zarr V2 store, the array's `fill_value` is the CF
    `_FillValue` (xarray reads it so), and it comes before the EOPF attribute."""
    store_path = tmp_path / "source.zarr"
    group = zarr.open_group(store_path, mode="w", zarr_format=2)
    group.create_array("level/var", shape=(2, 2), dtype="uint8", fill_value=7).attrs.update(
        {"_ARRAY_DIMENSIONS": ["y", "x"], "fill_value": 0}
    )
    tree = xr.open_datatree(str(store_path), engine="zarr", consolidated=False)
    assert DataTreeSourceReader(tree).nodata("level/var") == 7


def test_zarr_source_reader_refuses_a_zarr_v2_group() -> None:
    """A Zarr V2 group is not read directly: its `fill_value` means something
    else to xarray than a Zarr V3 array's, so the tree reader takes it."""
    group = zarr.open_group({}, mode="w", zarr_format=2)
    with pytest.raises(ValueError, match="open it as an xarray DataTree"):
        ZarrSourceReader(group)
