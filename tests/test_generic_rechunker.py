"""Tests for the generic rechunking pipeline (eopf_geozarr.generic_optimization).

These call ``create_generic_geozarr_dataset`` directly, so they need no ``eopf``
install. The CPM writer's ``generic_rechunker=True`` option is tested in
``tests/test_cpm_writer.py``.
"""

from __future__ import annotations

import json
import os
import pathlib
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import xarray as xr
import zarr
from pydantic_zarr.core import tuplify_json
from pydantic_zarr.v3 import GroupSpec
from structlog.testing import capture_logs
from zarr.codecs import BloscCodec

from eopf_geozarr.conversion.utils import band_array_paths
from eopf_geozarr.generic_optimization.generic_converter import create_generic_geozarr_dataset
from eopf_geozarr.zarr_io import read_documents

from .conftest import create_zarrv3_group_from_json, get_stem

if TYPE_CHECKING:
    from collections.abc import Iterable

s1_grdh_example_json_paths = tuple(pathlib.Path("tests/_test_data/s1_grdh_examples").glob("*.json"))
s1_slc_example_json_paths = tuple(pathlib.Path("tests/_test_data/s1_slc_examples").glob("*.json"))
#: Output snapshots of the S1 examples, rewritten by `REGENERATE_SNAPSHOTS=1 pytest -k snapshot`.
S1_SNAPSHOT_DIR = pathlib.Path("tests/_test_data/optimized_s1_examples")


def build_synthetic_tree() -> xr.DataTree:
    """A small product that is neither S2 nor OLCI.

    Two leaf groups with data (one larger than the test chunk size, one
    smaller) and one empty group.
    """
    tree = xr.DataTree()
    tree["measurements"] = xr.Dataset(
        {
            "amplitude": (
                ("azimuth_time", "slant_range"),
                np.arange(300 * 500, dtype="float32").reshape(300, 500),
            )
        },
        coords={"azimuth_time": np.arange(300), "slant_range": np.arange(500)},
    )
    tree["conditions/geometry"] = xr.Dataset(
        {
            "incidence_angle": (
                ("y", "x"),
                np.linspace(20.0, 45.0, 40 * 60, dtype="float32").reshape(40, 60),
            )
        }
    )
    tree["quality/empty"] = xr.Dataset()
    return tree


def build_scaled_tree() -> xr.DataTree:
    """A tree whose only variable is stored on disk as scaled uint16."""
    variable = xr.DataArray(
        np.linspace(1.0, 100.0, 40 * 60, dtype="float32").reshape(40, 60), dims=("y", "x")
    )
    variable.encoding = {"dtype": "uint16", "scale_factor": 0.5, "add_offset": 1.0, "_FillValue": 0}
    tree = xr.DataTree()
    tree["measurements"] = xr.Dataset({"reflectance": variable})
    return tree


def leaf_groups_with_data(tree: xr.DataTree) -> list[str]:
    """Groups the rechunker converts: no child groups, at least one data variable."""
    return sorted(
        path
        for path in tree.groups
        if path != "/" and not tree[path].children and tree[path].data_vars
    )


def open_zarrv3_example(source_path: pathlib.Path, tmp_path: pathlib.Path) -> xr.DataTree:
    """Build a Zarr V3 product fixture at its full size and open it like the SAFE reader.

    Reading from Zarr attaches on-disk encoding (`dtype`, `units`, `calendar`,
    `fill_value`, ...) to every variable, while the CPM SAFE reader hands the
    writer variables with an empty encoding. Clear it so the converter gets the
    same input as in a SAFE -> geozarr conversion.
    """
    store = create_zarrv3_group_from_json(source_path, tmp_path)
    tree = xr.open_datatree(store, engine="zarr", chunks={})
    for node in tree.subtree:
        for variable in node.variables.values():
            variable.encoding = {}
    return tree


def codec_names(array: zarr.Array) -> list[str]:
    """Codec class names, including those nested in a sharding codec."""
    names: list[str] = []
    for codec in array.metadata.codecs:  # type: ignore[union-attr]
        names.append(type(codec).__name__)
        names.extend(type(inner).__name__ for inner in getattr(codec, "codecs", ()))
    return names


def read_array(output_path: pathlib.Path, path: str) -> zarr.Array:
    """Open one written array of the output store."""
    array = zarr.open_group(str(output_path), mode="r")[path]
    assert isinstance(array, zarr.Array), f"{path} is not an array"
    return array


def stac_assets(output_path: pathlib.Path, group: str = "") -> dict[str, dict[str, Any]]:
    """The `stac_discovery` assets of a group (the root by default) of the output store."""
    stac: Any = zarr.open_group(str(output_path), path=group, mode="r").attrs["stac_discovery"]
    return stac["assets"]


def assert_one_asset_per_data_array(output_path: pathlib.Path, subroots: Iterable[str]) -> None:
    """Every written measurement array has exactly one asset; no asset points to nothing.

    The converter adds assets only for arrays in a `measurements` group. Assets the
    source product already carries (e.g. `conditions/*`, `quality/*`) pass through,
    so they are allowed, but each must reference a written data array and none may
    repeat. The same holds in each subroot, restricted to arrays inside it.
    Coordinates get no asset. Hrefs are relative to the store root, also in the subroots.
    """
    result = xr.open_datatree(str(output_path), engine="zarr", chunks={})
    data_arrays = {
        f"{path.rstrip('/')}/{name}" for path in result.groups for name in result[path].data_vars
    }
    measurement_arrays = {href for href in data_arrays if "/measurements" in href}

    def check(hrefs: list[str], arrays: set[str], where: str) -> None:
        duplicates = sorted({href for href in hrefs if hrefs.count(href) > 1})
        assert duplicates == [], f"{where}: duplicate asset hrefs"
        assert sorted(set(hrefs) - arrays) == [], f"{where}: assets without a written array"
        missing = sorted(href for href in measurement_arrays & arrays if href not in hrefs)
        assert missing == [], f"{where}: measurement arrays without an asset"

    root_hrefs = [asset["href"] for asset in stac_assets(output_path).values()]
    check(root_hrefs, data_arrays, "root")
    for subroot in subroots:
        sub_arrays = {href for href in data_arrays if href.startswith(f"/{subroot}/")}
        sub_hrefs = [asset["href"] for asset in stac_assets(output_path, subroot).values()]
        check(sub_hrefs, sub_arrays, f"/{subroot}")


def convert(
    tree: xr.DataTree, tmp_path: pathlib.Path, **overrides: Any
) -> tuple[xr.DataTree, pathlib.Path]:
    """Run the rechunker with small-array defaults; return its result and the output path."""
    options: dict[str, Any] = {
        "spatial_chunk": 128,
        "enable_sharding": True,
        "compression_level": 3,
    } | overrides
    output_path = tmp_path / "out.zarr"
    with capture_logs():
        result = create_generic_geozarr_dataset(tree, str(output_path), **options)
    return result, output_path


def test_writes_every_leaf_group_with_data(tmp_path: pathlib.Path) -> None:
    """Every leaf group with data is written; empty groups are skipped."""
    _, output_path = convert(build_synthetic_tree(), tmp_path)

    root = zarr.open_group(str(output_path), mode="r")
    assert "amplitude" in root["measurements"]
    assert "incidence_angle" in root["conditions/geometry"]
    assert "quality/empty" not in root


def test_chunks_are_capped_at_spatial_chunk(tmp_path: pathlib.Path) -> None:
    """Chunks are `min(spatial_chunk, size)` along each dimension."""
    _, output_path = convert(build_synthetic_tree(), tmp_path, spatial_chunk=128)

    assert read_array(output_path, "measurements/amplitude").chunks == (128, 128)
    # Smaller than spatial_chunk in both dimensions: one chunk for the whole array.
    assert read_array(output_path, "conditions/geometry/incidence_angle").chunks == (40, 60)


@pytest.mark.parametrize(
    ("enable_sharding", "expected_shards"),
    [
        # One shard per array, rounded up to a whole number of 128-chunks.
        (True, (384, 512)),
        (False, None),
    ],
)
def test_sharding(
    tmp_path: pathlib.Path, enable_sharding: bool, expected_shards: tuple[int, ...] | None
) -> None:
    _, output_path = convert(build_synthetic_tree(), tmp_path, enable_sharding=enable_sharding)

    assert read_array(output_path, "measurements/amplitude").shards == expected_shards
    # Smaller than spatial_chunk: a single chunk, so never sharded.
    assert read_array(output_path, "conditions/geometry/incidence_angle").shards is None


def test_compression_is_zstd_at_requested_level(tmp_path: pathlib.Path) -> None:
    _, output_path = convert(build_synthetic_tree(), tmp_path, compression_level=7)

    (compressor,) = read_array(output_path, "measurements/amplitude").compressors
    assert isinstance(compressor, BloscCodec)
    assert compressor.cname == "zstd"
    assert compressor.clevel == 7


def test_data_round_trips(tmp_path: pathlib.Path) -> None:
    tree = build_synthetic_tree()
    _, output_path = convert(tree, tmp_path)

    for path in ("measurements/amplitude", "conditions/geometry/incidence_angle"):
        np.testing.assert_array_equal(read_array(output_path, path)[:], tree[path].values)


def test_default_keeps_packed_integers(tmp_path: pathlib.Path) -> None:
    """Without `scale_offset_codec`, packed variables are written as in the ESA product."""
    _, output_path = convert(build_scaled_tree(), tmp_path)

    reflectance = read_array(output_path, "measurements/reflectance")
    assert reflectance.dtype == np.dtype("uint16")
    assert reflectance.attrs["scale_factor"] == 0.5
    assert reflectance.attrs["add_offset"] == 1.0
    assert reflectance.attrs["_FillValue"] == 0
    assert "ScaleOffset" not in codec_names(reflectance)


def test_scale_offset_codec_packs_with_zarr_codecs(tmp_path: pathlib.Path) -> None:
    """With `scale_offset_codec`, the packing is in Zarr codecs, not CF attributes."""
    _, output_path = convert(build_scaled_tree(), tmp_path, scale_offset_codec=True)

    reflectance = read_array(output_path, "measurements/reflectance")
    assert reflectance.dtype == np.dtype("float32")
    assert {"ScaleOffset", "CastValue"} <= set(codec_names(reflectance))
    assert "scale_factor" not in reflectance.attrs
    assert "add_offset" not in reflectance.attrs


@pytest.mark.parametrize("scale_offset_codec", [True, False], ids=["codec", "cf"])
@pytest.mark.parametrize("dtype", ["int32", "complex64"])
def test_non_float_variables_keep_their_dtype(
    tmp_path: pathlib.Path, dtype: str, scale_offset_codec: bool
) -> None:
    """Variables that are not floats are written with their dtype intact.

    Covers the S1 SLC `measurements/slc` (complex64) array; a NaN fill value
    cannot be encoded for integer or complex dtypes.
    """
    tree = xr.DataTree()
    tree["measurements"] = xr.Dataset({"values": (("y", "x"), np.ones((40, 60), dtype=dtype))})

    _, output_path = convert(tree, tmp_path, scale_offset_codec=scale_offset_codec)

    assert read_array(output_path, "measurements/values").dtype == np.dtype(dtype)


def test_root_metadata_is_consolidated(tmp_path: pathlib.Path) -> None:
    _, output_path = convert(build_synthetic_tree(), tmp_path)

    root = zarr.open_group(str(output_path), mode="r")
    assert root.metadata.consolidated_metadata is not None


def test_parent_measurements_group_is_consolidated(tmp_path: pathlib.Path) -> None:
    """A `measurements` group with only child groups (as in S3 SLSTR) gets its own consolidated metadata.

    The converter records such a parent as `None`, so `updated_root_consolidation`
    consolidates it although it holds no data itself.
    """
    tree = xr.DataTree()
    tree["measurements/inadir"] = xr.Dataset(
        {"s7_bt": (("rows", "columns"), np.ones((4, 4), "float32"))}
    )

    _, output_path = convert(tree, tmp_path)

    zmeta = json.loads((output_path / "measurements" / "zarr.json").read_text())
    consolidated = zmeta.get("consolidated_metadata")
    assert isinstance(consolidated, dict), "measurements: not consolidated"
    assert {"inadir", "inadir/s7_bt"} <= set(consolidated["metadata"])


@pytest.mark.parametrize("scale_offset_codec", [False, True], ids=["cf", "codec"])
def test_stac_assets_get_statistics_of_stored_values(
    tmp_path: pathlib.Path, scale_offset_codec: bool
) -> None:
    """Each `stac_discovery` asset of an array gets a STAC Statistics Object.

    The statistics are of the values as stored, with nodata masked: counts in the CF
    layout (scale/offset not applied), physical values with the Zarr scale-offset
    codecs (which decode them). Assets that reference a group get none.
    """
    tree = build_scaled_tree()
    reflectance = tree["measurements"].dataset["reflectance"]
    values = reflectance.values.copy()
    values[0, :10] = np.nan  # written as the `_FillValue` 0
    tree["measurements"] = tree["measurements"].dataset.assign(
        reflectance=reflectance.copy(data=values)
    )
    tree.attrs["stac_discovery"] = {
        "assets": {
            "reflectance": {"href": "/measurements/reflectance"},
            "measurements": {"href": "/measurements"},
        }
    }

    _, output_path = convert(tree, tmp_path, scale_offset_codec=scale_offset_codec)

    assets = stac_assets(output_path)
    assert "statistics" not in assets["measurements"]
    statistics = assets["reflectance"]["statistics"]
    counts = np.round((values[~np.isnan(values)] - 1.0) / 0.5)
    valid = counts * 0.5 + 1.0 if scale_offset_codec else counts
    assert statistics["count"] == valid.size
    assert statistics["valid_percent"] == pytest.approx(100.0 * valid.size / values.size)
    assert statistics["minimum"] == pytest.approx(valid.min())
    assert statistics["maximum"] == pytest.approx(valid.max())
    assert statistics["mean"] == pytest.approx(valid.mean())
    assert statistics["stddev"] == pytest.approx(valid.std())


def test_band_array_paths_selects_measurements_and_multiscale_levels(
    tmp_path: pathlib.Path,
) -> None:
    """Statistics are computed for measurement arrays and multiscale levels only."""
    output_path = tmp_path / "store.zarr"
    root = zarr.open_group(str(output_path), mode="w")
    paths = {
        "measurements/reflectance/r10m/b02": True,  # measurement
        "S01SIWGRD_X/measurements/grd": True,  # measurement in an S1 subroot
        "quality/atmosphere/r120m/aot": True,  # level of a multiscale pyramid
        "conditions/geometry/sun_angles": False,  # metadata
        "S01SIWGRD_X/quality/calibration/beta_nought": False,  # metadata in a subroot
        "conditions/mask/detector_footprint/r10m/b02": False,  # level group, but no pyramid
    }
    for path in paths:
        root.create_array(path, shape=(2, 2), dtype="uint16")
    root["quality/atmosphere"].attrs["multiscales"] = {"layout": []}

    selected = band_array_paths(str(output_path), paths)

    assert selected == {path for path, is_band in paths.items() if is_band}


def test_returns_the_written_output(tmp_path: pathlib.Path) -> None:
    """The result is the tree read back from the output, not the input tree."""
    result, _ = convert(build_synthetic_tree(), tmp_path, spatial_chunk=128)

    assert result["measurements/amplitude"].encoding["chunks"] == (128, 128)


def test_writes_variables_of_groups_with_children(tmp_path: pathlib.Path) -> None:
    tree = xr.DataTree()
    tree["measurements"] = xr.Dataset({"parent_var": (("y", "x"), np.ones((4, 4), "float32"))})
    tree["measurements/child"] = xr.Dataset({"child_var": (("y", "x"), np.ones((4, 4), "float32"))})

    _, output_path = convert(tree, tmp_path)

    root = zarr.open_group(str(output_path), mode="r")
    assert "child_var" in root["measurements/child"]
    assert "parent_var" in root["measurements"]


@pytest.mark.filterwarnings("ignore:.*:UserWarning")
@pytest.mark.parametrize("scale_offset_codec", [True, False], ids=["codec", "cf"])
@pytest.mark.parametrize("source_path", s1_grdh_example_json_paths, ids=get_stem)
def test_s1_grdh_example_converts(
    source_path: pathlib.Path, tmp_path: pathlib.Path, scale_offset_codec: bool
) -> None:
    """Every data group of a full-size S1 GRDH product (Zarr V3) is written."""
    tree = open_zarrv3_example(source_path, tmp_path)
    expected_groups = leaf_groups_with_data(tree)
    assert expected_groups, "fixture has no data groups"

    _, output_path = convert(
        tree, tmp_path, spatial_chunk=1024, scale_offset_codec=scale_offset_codec
    )

    root = zarr.open_group(str(output_path), mode="r")
    missing = [group for group in expected_groups if group.lstrip("/") not in root]
    assert missing == []
    for product in tree.children:
        grd = read_array(output_path, f"{product}/measurements/grd")
        assert grd.shape == tree[f"{product}/measurements/grd"].shape
        assert grd.chunks[1:] == (1024, 1024)

    # The root and each subroot STAC get statistics for the assets of the numeric
    # measurement arrays only, not for the small metadata arrays (calibration, ...).
    # Asset hrefs are relative to the store root, also in the subroots.
    for group in ("", *tree.children):
        assets = stac_assets(output_path, group)
        numeric = {
            key: asset["href"].strip("/")
            for key, asset in assets.items()
            if isinstance(node := root.get(asset["href"].strip("/")), zarr.Array)
            and np.issubdtype(node.dtype, np.number)
        }
        measurements = {key for key, href in numeric.items() if "/measurements/" in f"/{href}"}
        assert measurements, f"{group or '/'}: no assets of measurement arrays"
        assert set(numeric) - measurements, f"{group or '/'}: no metadata assets to skip"
        assert {key for key, asset in assets.items() if "statistics" in asset} == measurements

    assert_one_asset_per_data_array(output_path, tree.children)


def build_two_burst_tree() -> xr.DataTree:
    """A tiny S1 SLC-like product: two burst subroots, CPM-style root assets of the last burst."""
    bursts = ("S01SIWSLC_X_IW1_258175", "S01SIWSLC_X_IW3_258176")
    tree = xr.DataTree()
    for burst in bursts:
        tree[f"{burst}/measurements"] = xr.Dataset(
            {"slc": (("azimuth_time", "slant_range_time"), np.ones((4, 6), dtype="int16"))},
            coords={"azimuth_time": np.arange(4), "slant_range_time": np.arange(6)},
        )
        tree[f"{burst}/conditions/gcp"] = xr.Dataset(
            {
                "latitude": ("gcp", np.linspace(40.0, 41.0, 3)),
                "azimuth_time_gcp": ("gcp", np.arange(3.0)),
            }
        )
        tree[burst].attrs["stac_discovery"] = {
            "assets": {},
            "properties": {"product:type": "S01SIWSLC"},
        }
    tree.attrs["stac_discovery"] = {
        "assets": {"slc": {"href": f"/{bursts[1]}/measurements/slc", "title": "slc"}},
        "properties": {"product:type": "S01SIWSLC"},
    }
    return tree


def test_two_burst_product_gets_one_asset_per_measurement_array_with_fixed_keys(
    tmp_path: pathlib.Path,
) -> None:
    """End to end: the written root and subroot metadata carry an asset for every measurement array.

    Assets are added only for arrays in a `measurements` group, so the `conditions/gcp`
    arrays (which the source carries no asset for) get none. Keys follow
    `<var>_<group>[_<swath>_<burst>]`; the measurement assets get statistics.
    """
    tree = build_two_burst_tree()

    _, output_path = convert(tree, tmp_path)

    assets = stac_assets(output_path)
    # the stale CPM root asset `slc` (pointing at the last burst only) is dropped for SLC
    assert set(assets) == {"slc_IW1_258175", "slc_IW3_258176"}
    assert {key for key, asset in assets.items() if "statistics" in asset} == {
        "slc_IW1_258175",
        "slc_IW3_258176",
    }
    assert_one_asset_per_data_array(output_path, tree.children)


def test_complex_measurement_gets_no_statistics(tmp_path: pathlib.Path) -> None:
    """Current behaviour: a complex array (S1 SLC `slc`) has an asset, but no statistics."""
    tree = build_two_burst_tree()
    for burst in tree.children:
        tree[f"{burst}/measurements"] = tree[f"{burst}/measurements"].dataset.astype("complex64")

    _, output_path = convert(tree, tmp_path)

    assert not [asset for asset in stac_assets(output_path).values() if "statistics" in asset]


def _drop_geozarr_version(node: object) -> object:
    """Copy of `node` without any `EOPF_GEOZARR` key (the version changes with every commit)."""
    if isinstance(node, dict):
        return {k: _drop_geozarr_version(v) for k, v in node.items() if k != "EOPF_GEOZARR"}
    if isinstance(node, list):
        return [_drop_geozarr_version(v) for v in node]
    return node


def _assert_same_except_geozarr_version(
    observed: dict[str, Any],
    expected: dict[str, Any],
) -> None:
    """Every node of `observed` equals its `expected` node, apart from the `EOPF_GEOZARR` version."""

    # Compare as JSON: a NaN fill value never equals itself as a float.
    def canonical(node: Any) -> str:
        return json.dumps(_drop_geozarr_version(node.model_dump()), sort_keys=True)

    differing = [key for key in observed if canonical(observed[key]) != canonical(expected[key])]
    assert differing == []


@pytest.mark.filterwarnings("ignore:.*:UserWarning")
@pytest.mark.filterwarnings("ignore:.*:RuntimeWarning")
@pytest.mark.parametrize(
    "source_path", s1_grdh_example_json_paths + s1_slc_example_json_paths, ids=get_stem
)
def test_s1_example_snapshot(source_path: pathlib.Path, tmp_path: pathlib.Path) -> None:
    """Compare the output structure of an S1 example (Zarr V3) against a stored snapshot.

    Any change to array metadata (dtype, fill value, chunks, codecs, attributes,
    including the `stac_discovery` assets) or to the set of arrays shows up here.
    When a change is intended, regenerate the snapshots with
    `REGENERATE_SNAPSHOTS=1 pytest -k snapshot` and review the JSON diff.
    """
    tree = open_zarrv3_example(source_path, tmp_path)

    _, output_path = convert(tree, tmp_path, spatial_chunk=1024)

    observed_json = GroupSpec.from_stored_metadata_json(
        read_documents(zarr.open_group(str(output_path), use_consolidated=False))
    ).model_dump(mode="json")
    snapshot_path = S1_SNAPSHOT_DIR / (source_path.stem + ".json")
    if os.environ.get("REGENERATE_SNAPSHOTS"):
        snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        snapshot_path.write_text(json.dumps(observed_json, indent=2, sort_keys=True) + "\n")

    assert_one_asset_per_data_array(output_path, tree.children)

    observed = GroupSpec(**tuplify_json(observed_json)).to_flat()
    expected = GroupSpec(**tuplify_json(json.loads(snapshot_path.read_text()))).to_flat()
    assert set(observed) == set(expected)

    _assert_same_except_geozarr_version(observed, expected)
