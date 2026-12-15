"""Integration tests for `convert_s3_optimized` (Sentinel-3 OLCI and SLSTR)."""

from __future__ import annotations

import json
import os
import warnings
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import rioxarray  # noqa: F401
import xarray as xr
import zarr
from pydantic_zarr.core import tuplify_json
from pydantic_zarr.v3 import GroupSpec
from zarr.core.metadata import ArrayV3Metadata

from eopf_geozarr.zarr_io import read_documents

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable

from eopf_geozarr.s3_optimization.s3_converter import convert_s3_optimized

# A 8x8 nodata block in r0 covers the coarsest pixel [0, 0] of both pyramids:
# EFR r3 (factor 8) and ERR r2 (factor 4).
_OLCI_NODATA_BLOCK = 8
_OLCI_SCALE_FACTOR = 0.013634907081723213  # oa01_radiance
_OLCI_ADD_OFFSET = 0.0
_OLCI_FILL_VALUE = 65535
_OLCI_TIE_POINT_COLUMNS = 4


def _make_minimal_olci_datatree(
    *, product_type: str, rows: int, cols: int, orphans: bool
) -> xr.DataTree:
    """Shared builder for `_make_minimal_olci_efr_datatree` / `_make_minimal_olci_err_datatree`."""
    rng = np.random.default_rng(0)
    swath = ("rows", "columns")

    def _radiance(shape: tuple[int, int], dims: tuple[str, str]) -> xr.DataArray:
        packed = rng.integers(0, 6000, size=shape).astype("uint16")
        if dims == swath:
            packed[:_OLCI_NODATA_BLOCK, :_OLCI_NODATA_BLOCK] = _OLCI_FILL_VALUE
        attrs = {
            "standard_name": "toa_upwelling_spectral_radiance",
            "scale_factor": _OLCI_SCALE_FACTOR,
            "add_offset": _OLCI_ADD_OFFSET,
            "_FillValue": _OLCI_FILL_VALUE,
        }
        return xr.DataArray(packed, dims=dims, attrs=attrs)

    def _latlon(n_cols: int) -> dict[str, tuple[tuple[str, str], np.ndarray, dict[str, str]]]:
        lat, lon = np.meshgrid(
            45.0 + 0.003 * np.arange(rows), 10.0 + 0.003 * np.linspace(0, cols - 1, n_cols),
            indexing="ij",
        )  # fmt: skip
        return {
            "latitude": (swath, lat, {"standard_name": "latitude"}),
            "longitude": (swath, lon, {"standard_name": "longitude"}),
        }

    measurements = xr.Dataset(
        {"oa01_radiance": _radiance((rows, cols), swath)}, coords=_latlon(cols)
    )
    quality = xr.Dataset(
        {
            "quality_flags": xr.DataArray(
                rng.integers(0, 2**31, size=(rows, cols), dtype="uint32"), dims=swath
            )
        }
    )
    # Tie-point grid: same rows, far fewer columns than the image grid.
    geometry = xr.Dataset(
        {"sza": (swath, rng.uniform(0.0, 90.0, (rows, _OLCI_TIE_POINT_COLUMNS)))},
        coords=_latlon(_OLCI_TIE_POINT_COLUMNS),
    )

    dt = xr.DataTree()
    dt.attrs = {"stac_discovery": {"properties": {"product:type": product_type}}}
    dt["measurements"] = xr.DataTree(measurements)
    dt["quality"] = xr.DataTree(quality)
    dt["conditions/geometry"] = xr.DataTree(geometry)
    if orphans:
        # Pixels removed from the image grid, per row (EFR only).
        dt["measurements/orphans"] = xr.DataTree(
            xr.Dataset(
                {"oa01_radiance": _radiance((rows, 2), ("rows", "removed_pixels"))},
                coords={"removed_pixels": np.arange(2)},
            )
        )
    return dt


def _make_minimal_olci_efr_datatree() -> xr.DataTree:
    """Build a tiny OLCI L1 EFR (full resolution) DataTree for behavior tests.

    Product type `S03OLCEFR` (FR pyramid r0..r3). A 40x48 swath, wider than
    tall like the real 4091x4865 product, with `measurements` (+ `orphans`),
    `quality` and `conditions/geometry` on a tie-point grid. One radiance band,
    packed like ESA OLCI L1 (uint16, `scale_factor`, `_FillValue` 65535), with
    a `_OLCI_NODATA_BLOCK` fill block in the top-left corner.

    The tree is as the CLI opens products (`mask_and_scale=False`): packed
    integers with the CF values in `.attrs`. Decoded input is not supported.
    """
    return _make_minimal_olci_datatree(product_type="S03OLCEFR", rows=40, cols=48, orphans=True)


def _make_minimal_olci_err_datatree() -> xr.DataTree:
    """Build a tiny OLCI L1 ERR (reduced resolution) DataTree for behavior tests.

    Product type `S03OLCERR` (RR pyramid r0..r2). A 64x16 swath, a long narrow
    strip like the real 15105x1217 product, and no `orphans` group. Otherwise
    as `_make_minimal_olci_efr_datatree`.
    """
    return _make_minimal_olci_datatree(product_type="S03OLCERR", rows=64, cols=16, orphans=False)


# Packing of the SLSTR L2 `lst` band, as in the real CPM product.
_SLSTR_LST_SCALE_FACTOR = 0.0020000000949949026
_SLSTR_LST_ADD_OFFSET = 290.0
_SLSTR_LST_FILL_VALUE = -32768
_SLSTR_TIE_POINT_COLUMNS = 4
# Packing of the SLSTR L2 int32 microdegree lat/lon in `measurements`, as in the real
# CPM product. The fill value sits under the non-CF key `fill_value`.
_SLSTR_LATLON_SCALE_FACTOR = 1e-06
_SLSTR_LATLON_FILL_VALUE = -2147483648
_SLSTR_LATLON_VALID_MAX_DEGREES = {"latitude": 90, "longitude": 180}
_SLSTR_LATLON_ATTRS: dict[str, dict[str, Any]] = {
    "latitude": {
        "long_name": "latitude of detector FOV centre on the earth's surface",
        "standard_name": "latitude",
        "units": "degrees_north",
    },
    "longitude": {
        "long_name": "longitude of detector FOV centre on the earth's surface",
        "standard_name": "longitude",
        "units": "degrees_east",
    },
}


def _make_minimal_slstr_lst_datatree() -> xr.DataTree:
    """Build a tiny SLSTR L2 LST DataTree for behavior tests.

    Product type `S03SLSLST` (pyramid r0..r2). A 40x48 swath with the layout,
    dtypes and attributes of the real CPM product, as the CLI opens it
    (`mask_and_scale=False`): packed integers with every CF value in `.attrs`.
    As xarray does on open, each `coordinates` attr is moved to `.encoding`.

    - `measurements`: the `lst` band, packed int16 (`scale_factor` 0.002,
      `add_offset` 290, `_FillValue` -32768, valid range +/-32767) with a
      `_OLCI_NODATA_BLOCK` fill block in the top-left corner, and int32 microdegree
      `latitude`/`longitude` as data variables (`lst` names `latitude_in
      longitude_in` as its coordinates, which do not exist). Both are packed with
      `scale_factor` 1e-06, `add_offset` 0, the non-CF `fill_value` -2147483648 and
      their valid range in microdegrees.
    - `quality`: the uint16 `confidence_in` bitmask with its flags.
    - `conditions/geometry`: a tie-point grid (same rows, far fewer columns) with
      `sat_zenith_tn` and float64 degree lat/lon as its coordinates, all with a NaN
      `_FillValue`.
    """
    rows, cols = 40, 48
    rng = np.random.default_rng(0)
    swath = ("rows", "columns")

    def _array(
        stored: np.ndarray, attrs: dict[str, Any], coordinates: str | None = None
    ) -> xr.DataArray:
        """*stored* over the swath dims, with its `coordinates` attr in `.encoding`."""
        da = xr.DataArray(stored, dims=swath, attrs=attrs)
        if coordinates is not None:
            da.encoding["coordinates"] = coordinates
        return da

    def _degrees(column_positions: np.ndarray) -> dict[str, np.ndarray]:
        """Latitude/longitude in degrees for every row at the given column positions."""
        lat, lon = np.meshgrid(
            45.0 + 0.009 * np.arange(rows), 10.0 + 0.009 * column_positions, indexing="ij"
        )
        return {"latitude": lat, "longitude": lon}

    lst = rng.integers(-5000, 15000, size=(rows, cols)).astype("int16")
    lst[:_OLCI_NODATA_BLOCK, :_OLCI_NODATA_BLOCK] = _SLSTR_LST_FILL_VALUE
    measurements: dict[str, xr.DataArray] = {
        "lst": _array(
            lst,
            {
                "_FillValue": _SLSTR_LST_FILL_VALUE,
                "add_offset": _SLSTR_LST_ADD_OFFSET,
                "long_name": "gridded land surface temperature",
                "scale_factor": _SLSTR_LST_SCALE_FACTOR,
                "short_name": "lst",
                "standard_name": "surface_temperature",
                "units": "K",
                "valid_max": 32767,
                "valid_min": -32767,
            },
            "latitude_in longitude_in",
        )
    }
    for name, degrees in _degrees(np.arange(cols, dtype="float64")).items():
        valid_max = _SLSTR_LATLON_VALID_MAX_DEGREES[name] * 1_000_000
        measurements[name] = _array(
            np.round(degrees / _SLSTR_LATLON_SCALE_FACTOR).astype("int32"),
            {
                **_SLSTR_LATLON_ATTRS[name],
                "add_offset": 0.0,
                "dtype": "<i4",
                "fill_value": _SLSTR_LATLON_FILL_VALUE,
                "scale_factor": _SLSTR_LATLON_SCALE_FACTOR,
                "valid_max": valid_max,
                "valid_min": -valid_max,
            },
        )

    tie_points: dict[str, xr.DataArray] = {}
    for name, degrees in _degrees(np.linspace(0, cols - 1, _SLSTR_TIE_POINT_COLUMNS)).items():
        valid_max = float(_SLSTR_LATLON_VALID_MAX_DEGREES[name])
        tie_points[name] = _array(
            degrees,
            {
                **_SLSTR_LATLON_ATTRS[name],
                "_FillValue": np.nan,
                "dtype": "<f8",
                "valid_max": valid_max,
                "valid_min": -valid_max,
            },
        )

    dt = xr.DataTree()
    dt.attrs = {"stac_discovery": {"properties": {"product:type": "S03SLSLST"}}}
    dt["measurements"] = xr.DataTree(xr.Dataset(measurements))
    dt["quality"] = xr.DataTree(
        xr.Dataset(
            {
                "confidence_in": _array(
                    rng.integers(0, 2**16, size=(rows, cols), dtype="uint16"),
                    {
                        "dtype": "<u2",
                        "flag_masks": [2**bit for bit in range(16)],
                        "flag_meanings": (
                            "coastline ocean tidal land inland_water unfilled spare spare "
                            "cosmetic duplicate day twilight sun_glint snow summary_cloud "
                            "summary_pointing"
                        ),
                        "long_name": "global confidence flag from various tests",
                        "short_name": "confidence_in",
                    },
                )
            }
        )
    )
    # Tie-point grid: same rows, far fewer columns than the image grid.
    sat_zenith_tn = _array(
        rng.uniform(0.0, 60.0, (rows, _SLSTR_TIE_POINT_COLUMNS)),
        {
            "_FillValue": np.nan,
            "long_name": "satellite zenith angle",
            "short_name": "sat_zenith_tn",
            "standard_name": "satellite_zenith_angle",
            "units": "degrees",
        },
        "latitude longitude",
    )
    dt["conditions/geometry"] = xr.DataTree(
        xr.Dataset({"sat_zenith_tn": sat_zenith_tn}, coords=tie_points)
    )
    return dt


#: Orphan groups next to the pyramid levels: OLCI `orphans`, SLSTR `orphan`.
_ORPHAN_GROUPS = frozenset({"orphans", "orphan"})


def _assert_levels(
    out: str,
    expected_shapes: dict[str, tuple[int, int]],
    *,
    band: str = "oa01_radiance",
    dtype: str = "uint16",
) -> None:
    """`measurements` holds exactly the expected levels, each a packed *band* swath of *dtype*."""
    meas = zarr.open_group(out, mode="r")["measurements"]
    assert isinstance(meas, zarr.Group)
    assert {k for k in meas.group_keys() if k not in _ORPHAN_GROUPS} == set(expected_shapes)
    for level, shape in expected_shapes.items():
        for name in (band, "latitude", "longitude"):
            arr = meas[f"{level}/{name}"]
            assert isinstance(arr, zarr.Array)
            assert arr.shape == shape, f"{level}/{name}"
            assert arr.metadata.dimension_names == ("rows", "columns")  # type: ignore[union-attr]
            if name == band:
                assert arr.dtype == np.dtype(dtype), level


def _assert_copied(dt_in: xr.DataTree, out: str, path: str) -> None:
    """Every variable of the input group `path` is copied unchanged.

    The output is opened like the input (`mask_and_scale=False`), so dims, dtype
    and the packed values must match, and each array is stored with the input's dtype.
    """
    ds_in = dt_in[path].to_dataset()
    ds_out = xr.open_dataset(
        out, engine="zarr", group=path, consolidated=False, mask_and_scale=False
    )
    group = zarr.open_group(out, mode="r")[path]
    assert isinstance(group, zarr.Group)
    assert set(ds_out.variables) == set(ds_in.variables), path
    for name, var in ds_in.variables.items():
        observed = ds_out[name]
        assert observed.dims == var.dims, f"{path}/{name}"
        assert observed.dtype == var.dtype, f"{path}/{name}"
        np.testing.assert_array_equal(observed.values, var.values, err_msg=f"{path}/{name}")
        stored = group[str(name)]
        assert isinstance(stored, zarr.Array)
        assert stored.dtype == var.dtype, f"{path}/{name}"
    ds_out.close()


def test_convert_olci_efr(tmp_path: pathlib.Path) -> None:
    """EFR builds the 4-level FR pyramid and copies every other group through unchanged."""
    dt = _make_minimal_olci_efr_datatree()
    out = str(tmp_path / "olci_geozarr.zarr")
    result = convert_s3_optimized(dt, output_path=out)

    assert isinstance(result, xr.DataTree)
    assert {"/measurements/orphans", "/conditions/geometry", "/quality"} <= set(result.groups)

    _assert_levels(out, {"r0": (40, 48), "r1": (20, 24), "r2": (10, 12), "r3": (5, 6)})
    # Tie-point grid keeps its own (narrower) `columns`, orphans their `removed_pixels`.
    for path in ("measurements/orphans", "quality", "conditions/geometry"):
        _assert_copied(dt, out, path)


def test_convert_olci_err(tmp_path: pathlib.Path) -> None:
    """ERR builds the 3-level RR pyramid, copies every other group, and has no orphans."""
    dt = _make_minimal_olci_err_datatree()
    out = str(tmp_path / "olci_geozarr.zarr")
    result = convert_s3_optimized(dt, output_path=out)

    assert isinstance(result, xr.DataTree)
    assert {"/conditions/geometry", "/quality"} <= set(result.groups)
    assert "/measurements/orphans" not in result.groups

    _assert_levels(out, {"r0": (64, 16), "r1": (32, 8), "r2": (16, 4)})
    for path in ("quality", "conditions/geometry"):
        _assert_copied(dt, out, path)


def test_convert_slstr_lst(tmp_path: pathlib.Path) -> None:
    """LST builds the 3-level pyramid of `lst` and copies every other group through unchanged."""
    dt = _make_minimal_slstr_lst_datatree()
    out = str(tmp_path / "slstr_lst_geozarr.zarr")
    result = convert_s3_optimized(dt, output_path=out)

    assert isinstance(result, xr.DataTree)
    assert {"/conditions/geometry", "/quality"} <= set(result.groups)

    _assert_levels(out, {"r0": (40, 48), "r1": (20, 24), "r2": (10, 12)}, band="lst", dtype="int16")
    for path in ("quality", "conditions/geometry"):
        _assert_copied(dt, out, path)


def test_convert_slstr_lst_averages_fill_aware(tmp_path: pathlib.Path) -> None:
    """`lst` overviews are the fill-aware mean of each 2x2 block of the level before.

    The tree is raw (packed int16, CF values in `.attrs`), as the CLI opens products.
    The `_OLCI_NODATA_BLOCK` fill block in r0 makes the top-left pixel of r1 and r2
    all-fill, so it must stay -32768 rather than average to a value.
    """
    dt = _make_minimal_slstr_lst_datatree()
    out = str(tmp_path / "slstr_lst_geozarr.zarr")
    convert_s3_optimized(dt, output_path=out)
    meas = zarr.open_group(out, path="measurements", mode="r")

    def read(level: str) -> np.ndarray:
        arr = meas[f"{level}/lst"]
        assert isinstance(arr, zarr.Array), level
        return np.asarray(arr[:])

    fill = _SLSTR_LST_FILL_VALUE
    for source, target in (("r0", "r1"), ("r1", "r2")):
        values = read(source)
        rows, cols = values.shape[0] // 2 * 2, values.shape[1] // 2 * 2
        masked = np.where(values == fill, np.nan, values.astype("float64"))[:rows, :cols]
        blocks = masked.reshape(rows // 2, 2, cols // 2, 2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN blocks
            block_mean = np.nanmean(blocks, axis=(1, 3))
        expected = np.where(np.isnan(block_mean), fill, np.round(block_mean)).astype("int16")
        observed = read(target)
        np.testing.assert_array_equal(observed, expected, err_msg=target)
        assert observed[0, 0] == fill, target


def test_convert_slstr_lst_unscaled_longitude_gets_latitude_packing(tmp_path: pathlib.Path) -> None:
    """Packed int32 latitude and unscaled int32 longitude, both data variables, decode correctly at r1.

    Mirrors the CPM SLSTR LST product: `latitude` is int32 microdegrees with
    `scale_factor` 1e-06, `fill_value` and a valid range, while `longitude` holds the
    same int32 microdegrees without any packing attrs. Both are data variables, not
    coordinates. `fix_cpm__latlon_attrs` must copy the packing to `longitude` (with its
    own valid range), so each r1 cell decodes to the geodesic centroid of its 2x2 block;
    without the fix, `longitude` would be averaged as if its integers were degrees.
    """

    def _geodesic_center(lat_deg: np.ndarray, lon_deg: np.ndarray) -> tuple[float, float]:
        """Reference spherical centroid of a set of lat/lon positions, in degrees."""
        lat = np.deg2rad(np.asarray(lat_deg, dtype="float64"))
        lon = np.deg2rad(np.asarray(lon_deg, dtype="float64"))
        x = float((np.cos(lat) * np.cos(lon)).mean())
        y = float((np.cos(lat) * np.sin(lon)).mean())
        z = float(np.sin(lat).mean())
        return (
            float(np.rad2deg(np.arctan2(z, np.hypot(x, y)))),
            float(np.rad2deg(np.arctan2(y, x))),
        )

    rows, cols = 4, 4
    swath = ("rows", "columns")
    scale = 1e-6
    fill = np.iinfo("int32").min
    lat_deg, lon_deg = np.meshgrid(
        45.0 + 0.009 * np.arange(rows), 10.0 + 0.009 * np.arange(cols), indexing="ij"
    )
    latitude = xr.DataArray(
        np.round(lat_deg / scale).astype("int32"),
        dims=swath,
        attrs={
            "dtype": "<i4", "standard_name": "latitude", "units": "degrees_north",
            "scale_factor": scale, "add_offset": 0.0, "fill_value": fill,
            "valid_min": -90_000_000, "valid_max": 90_000_000,
        },
    )  # fmt: skip
    longitude = xr.DataArray(
        np.round(lon_deg / scale).astype("int32"),
        dims=swath,
        attrs={"dtype": "<i4", "standard_name": "longitude", "units": "degrees_east"},
    )
    lst = xr.DataArray(
        np.full((rows, cols), 1000, dtype="int16"),
        dims=swath,
        attrs={
            "scale_factor": _SLSTR_LST_SCALE_FACTOR,
            "add_offset": _SLSTR_LST_ADD_OFFSET,
            "_FillValue": _SLSTR_LST_FILL_VALUE,
        },
    )
    dt = xr.DataTree()
    dt.attrs = {"stac_discovery": {"properties": {"product:type": "S03SLSLST"}}}
    dt["measurements"] = xr.DataTree(
        xr.Dataset({"lst": lst, "latitude": latitude, "longitude": longitude})
    )

    out = str(tmp_path / "slstr_lst_geozarr.zarr")
    convert_s3_optimized(dt, output_path=out)

    r1 = zarr.open_group(out, path="measurements/r1", mode="r")
    for name, units, valid_max in (
        ("latitude", "degrees_north", 90_000_000),
        ("longitude", "degrees_east", 180_000_000),
    ):
        arr = r1[name]
        assert isinstance(arr, zarr.Array), name
        assert arr.dtype == np.dtype("int32"), name
        assert arr.fill_value == fill, name
        assert dict(arr.attrs) == {
            "standard_name": name,
            "units": units,
            "scale_factor": scale,
            "add_offset": 0.0,
            "_FillValue": fill,
            "valid_min": -valid_max,
            "valid_max": valid_max,
        }, name

    with xr.open_dataset(out, engine="zarr", group="measurements/r1", consolidated=False) as ds:
        assert ds["latitude"].shape == ds["longitude"].shape == (rows // 2, cols // 2)
        for i, j in np.ndindex(rows // 2, cols // 2):
            block = np.s_[2 * i : 2 * i + 2, 2 * j : 2 * j + 2]
            exp_lat, exp_lon = _geodesic_center(lat_deg[block], lon_deg[block])
            np.testing.assert_allclose(float(ds["latitude"][i, j]), exp_lat, atol=scale)
            np.testing.assert_allclose(float(ds["longitude"][i, j]), exp_lon, atol=scale)


def test_convert_olci_native_output_opens_as_datatree(tmp_path: object) -> None:
    """Acceptance for the default (native) mode: swath geometry, no CRS.

    The store keeps instrument geometry: r0 holds raw bands with 2-D
    lat/lon over (rows, columns) at exact input size, overview siblings
    halve it, the whole store opens with xr.open_datatree, and nothing
    fabricates a CRS (no spatial_ref, no grid_mapping, no proj: attrs).
    """
    dt = _make_minimal_olci_datatree(product_type="S03OLCEFR", rows=512, cols=512, orphans=False)
    out = str(tmp_path / "olci_native.zarr")  # type: ignore[operator]
    result = convert_s3_optimized(dt, output_path=out)

    opened = xr.open_datatree(out, engine="zarr", consolidated=False, chunks={})

    r0 = opened["/measurements/r0"].to_dataset()
    assert dict(r0.sizes) == {"rows": 512, "columns": 512}  # exact: no warp
    for level, size in (("r0", 512), ("r1", 256), ("r2", 128), ("r3", 64)):
        ds = opened[f"/measurements/{level}"].to_dataset()
        assert dict(ds.sizes) == {"rows": size, "columns": size}
        assert ds["latitude"].dims == ("rows", "columns")
        assert ds["longitude"].dims == ("rows", "columns")
        assert "spatial_ref" not in ds.variables
        assert "grid_mapping" not in ds["oa01_radiance"].attrs
        assert ds.rio.crs is None

    meas_group = zarr.open_group(out, mode="r")["measurements"]
    assert isinstance(meas_group, zarr.Group)
    meas_attrs = dict(meas_group.attrs)

    # excluding spatial: convention
    # assert meas_attrs["spatial:dimensions"] == ["rows", "columns"]

    assert not any(k.startswith("proj:") for k in meas_attrs)
    multiscales = meas_attrs["multiscales"]
    assert isinstance(multiscales, dict)
    layout = multiscales["layout"]
    assert isinstance(layout, list)

    # excluding spatial: convention
    # assert layout[0] == {"asset": "r0", "spatial:shape": [512, 512]}

    assert layout[0] == {"asset": "r0"}
    assert layout[1] == {
        "asset": "r1",
        "derived_from": "r0",
        "transform": {"scale": [2, 2], "translation": [0.0, 0.0]},
    }

    r0_group = meas_group["r0"]
    assert isinstance(r0_group, zarr.Group)
    r0_attrs = dict(r0_group.attrs)

    # excluding spatial: convention
    # assert r0_attrs["spatial:dimensions"] == ["rows", "columns"]

    assert not any(k.startswith("proj:") for k in r0_attrs)

    assert "/measurements/r0" in result.groups
    assert "/measurements/r1" in result.groups


@pytest.mark.parametrize(
    ("make_datatree", "levels", "orphans"),
    [
        (_make_minimal_olci_efr_datatree, ["r0", "r1", "r2", "r3"], True),
        (_make_minimal_olci_err_datatree, ["r0", "r1", "r2"], False),
    ],
    ids=("efr", "err"),
)
def test_convert_olci_layout_and_consolidation(
    tmp_path: pathlib.Path,
    make_datatree: Callable[..., xr.DataTree],
    levels: list[str],
    orphans: bool,
) -> None:
    """The multiscales layout chains the levels, and `measurements` is consolidated.

    Each overview is derived from the level before it by a 2x reduction, and
    each halves the previous level's shape (floor). `measurements` and the root each carry a
    consolidated block, so a reader can open `measurements` without listing it
    (#291, #303).
    """
    out = tmp_path / "olci_geozarr.zarr"
    convert_s3_optimized(make_datatree(), output_path=str(out))

    def meta(path: str) -> Any:
        return json.loads((out / path / "zarr.json").read_text())

    multiscales = meta("measurements")["attributes"]["multiscales"]
    assert multiscales["resampling_method"] == "average"
    layout = multiscales["layout"]
    assert [entry["asset"] for entry in layout] == levels
    assert layout[0] == {"asset": "r0"}
    for parent, entry in pairwise(layout):
        assert entry == {
            "asset": entry["asset"],
            "derived_from": parent["asset"],
            "transform": {"scale": [2, 2], "translation": [0.0, 0.0]},
        }

    shapes = [meta(f"measurements/{level}/oa01_radiance")["shape"] for level in levels]
    for previous, current in pairwise(shapes):
        assert current == [previous[0] // 2, previous[1] // 2]

    for path in ("", "measurements"):
        assert meta(path)["consolidated_metadata"] is not None, f"/{path}: no consolidated block"
    opened = xr.open_datatree(
        str(out / "measurements"), engine="zarr", consolidated=True, chunks={}
    )
    assert set(opened.children) == set(levels) | ({"orphans"} if orphans else set())


def _assert_radiance_dtype_and_attrs(
    group: zarr.Group, band_name: str, *, level_label: str
) -> None:
    """Assert that *band_name* in *group* is uint16 with CF packing and no stale attrs.

    This is a regression guard: the converter must preserve raw integer storage,
    CF scale/offset and the 65535 fill value, and must strip the source-only
    attrs `_eopf_attrs` and `dtype`. `valid_min`/`valid_max` are kept: the
    output stays packed, so they are still valid in the raw domain.
    """
    band = group[band_name]
    assert isinstance(band, zarr.Array), f"{level_label}/{band_name} is not a zarr.Array"
    assert band.dtype == np.dtype("uint16"), (
        f"{level_label}/{band_name}: expected uint16, got {band.dtype}"
    )
    attrs = dict(band.attrs)
    assert "scale_factor" in attrs, (
        f"{level_label}/{band_name}: scale_factor missing from attrs (got {list(attrs)})"
    )
    assert attrs.get("_FillValue") == _OLCI_FILL_VALUE, f"{level_label}/{band_name}"
    assert band.fill_value == _OLCI_FILL_VALUE, f"{level_label}/{band_name}"
    for stale_key in ("_eopf_attrs", "dtype"):
        assert stale_key not in attrs, (
            f"{level_label}/{band_name}: stale attr '{stale_key}' present in output attrs"
        )


def _assert_json_string_similarity_geozarrversion(
    observed: dict[str, Any],
    expected: dict[str, Any],
) -> None:
    # Compare as JSON: a NaN fill value never equals itself as a float.
    def canonical(node: object) -> str:
        return json.dumps(node.model_dump(), sort_keys=True)  # type: ignore[attr-defined]

    # catch differences in root stac_discovery such as EOPF_GEOZARR version which is commit-dependant
    different_keys = [
        key for key in observed if canonical(observed[key]) != canonical(expected[key])
    ]
    filtered_different_keys = []

    for key in different_keys:
        cobs, cexp = canonical(observed[key]), canonical(expected[key])
        if key == "" and "EOPF_GEOZARR" in cobs and "EOPF_GEOZARR" in cexp:
            import re

            recobs = re.sub(
                r'"EOPF_GEOZARR"\s*:\s*"[^"]*"\s*,\s*',
                "",
                cobs,
            )
            recexp = re.sub(
                r'"EOPF_GEOZARR"\s*:\s*"[^"]*"\s*,\s*',
                "",
                cexp,
            )

            if recobs != recexp:
                filtered_different_keys.append(key)

    assert filtered_different_keys == []


def _convert_and_compare_with_snapshot(
    group_path: pathlib.Path,
    tmp_path: pathlib.Path,
    *,
    snapshot_suffix: str,
    consolidated_paths: tuple[str, ...] = ("measurements", ""),
) -> zarr.Group:
    """Convert the S3 store at `group_path` and compare it with its golden file.

    We open the whole DataTree raw, as the CLI does (`mask_and_scale=False`,
    `decode_times=False`), so that conditions, quality, and measurements orphan
    subgroups are included in the conversion. The golden file is
    `optimized_s3_examples/<stem>-<snapshot_suffix>.json`.

    Any change to array metadata (dtype, fill value, chunks, codecs, attributes)
    or to the set of arrays shows up here. When a change is intended, regenerate
    the snapshot with `REGENERATE_SNAPSHOTS=1 pytest -k snapshot` and review
    the JSON diff.

    Returns the converted store's root group for product-specific checks.
    """
    dt_in = xr.open_datatree(
        str(group_path),
        engine="zarr",
        consolidated=False,
        chunks={},
        mask_and_scale=False,
        decode_times=False,
        decode_timedelta=False,
    )
    out = str(tmp_path / "out.zarr")
    convert_s3_optimized(dt_in, output_path=out, enable_sharding=True)

    # Each consolidated block is a snapshot, and read_documents below reads the
    # levels through the `measurements` block, so a stale block would hide a late
    # write. Re-consolidating a current store rewrites the same bytes (#303).
    for path in consolidated_paths:
        meta = Path(out, path, "zarr.json")
        before = meta.read_bytes()
        assert json.loads(before).get("consolidated_metadata"), f"/{path}: no block"
        zarr.consolidate_metadata(out, path=path or None, zarr_format=3)
        assert meta.read_bytes() == before, f"/{path}: consolidated block is stale"

    observed_group = zarr.open_group(out, use_consolidated=False)
    observed_structure_json = GroupSpec.from_stored_metadata_json(
        read_documents(observed_group)
    ).model_dump()

    expected_path = Path("tests/_test_data/optimized_s3_examples") / (
        f"{group_path.stem}-{snapshot_suffix}.json"
    )

    if os.environ.get("REGENERATE_SNAPSHOTS"):
        expected_path.write_text(
            json.dumps(observed_structure_json, indent=2, sort_keys=True) + "\n"
        )

    observed = GroupSpec(**tuplify_json(observed_structure_json)).to_flat()
    expected = GroupSpec(**tuplify_json(json.loads(expected_path.read_text()))).to_flat()
    assert set(observed) == set(expected)

    _assert_json_string_similarity_geozarrversion(observed, expected)
    return observed_group


def _assert_olci_conversion_matches_snapshot(
    group_path: pathlib.Path, tmp_path: pathlib.Path, expected_levels: list[str]
) -> None:
    """Convert the OLCI store at `group_path` and compare it with its golden file.

    The golden file is `optimized_s3_examples/<stem>-olc-native.json`;
    `<stem>-native.json` and `<stem>-epsg4326.json` in the same folder belong to
    the old OLCI converter and are not used by these tests.
    """
    observed_group = _convert_and_compare_with_snapshot(
        group_path, tmp_path, snapshot_suffix="olc-native"
    )

    # Dtype/attrs regression guard on every level: radiance must be stored as
    # uint16 with CF packing preserved and stale source attrs absent.
    meas_g = observed_group["measurements"]
    assert isinstance(meas_g, zarr.Group)
    levels = sorted(k for k in meas_g.group_keys() if k != "orphans")
    assert levels == expected_levels
    for level in levels:
        level_g = meas_g[level]
        assert isinstance(level_g, zarr.Group)
        _assert_radiance_dtype_and_attrs(level_g, "oa01_radiance", level_label=level)


def test_olci_efr_conversion_matches_snapshot(
    s3_olci_efr_v3_group_example: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    """Snapshot test: converted OLCI EFR structure must match committed golden file.

    The fixture is a Zarr v3 store built from a real CPM OLCI L1 EFR product
    (`product:type` S03OLCEFR), shrunk to test sizes, so the 16x16 measurements
    grid gets the FR pyramid r0..r3 (16, 8, 4, 2). The fixture uses the real
    product's dimension names: tie-point grids reuse 'columns' (at size 4) while
    measurement grids also use 'columns' (at size 16); orphan arrays use
    removed_pixels=4.
    """
    _assert_olci_conversion_matches_snapshot(
        s3_olci_efr_v3_group_example, tmp_path, ["r0", "r1", "r2", "r3"]
    )


def test_olci_err_conversion_matches_snapshot(
    s3_olci_err_v3_group_example: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    """Snapshot test: converted OLCI ERR structure must match committed golden file.

    The fixture is a Zarr v3 store built from a real CPM OLCI L1 ERR product
    (`product:type` S03OLCERR), shrunk to test sizes, so the 16x16 measurements
    grid gets the RR pyramid r0..r2 (16, 8, 4). Unlike EFR, ERR has no orphans.
    Tie-point grids reuse 'columns' (at size 4) as in EFR.
    """
    _assert_olci_conversion_matches_snapshot(
        s3_olci_err_v3_group_example, tmp_path, ["r0", "r1", "r2"]
    )


def test_slstr_lst_conversion_matches_snapshot(
    s3_slstr_lst_v3_group_example: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    """Snapshot test: converted SLSTR LST structure must match committed golden file.

    The fixture is a Zarr v3 store built from a real CPM SLSTR L2 LST product
    (`product:type` S03SLSLST), shrunk to test sizes: the 1 km swath is 16x20, so
    `/measurements` gets the pyramid r0..r2 (16x20, 8x10, 4x5) of the `lst` band,
    stored packed (int16 with CF `scale_factor`/`add_offset`, `_FillValue` -32768).
    `/measurements/orphan` (`orphan_pixels`=4) is copied as it is and is not part of
    the pyramid. The `conditions/time` group keeps its CF time variables as int64
    with `units`/`calendar` attributes. Golden file: `<stem>-sls-native.json`.
    """
    root = _convert_and_compare_with_snapshot(
        s3_slstr_lst_v3_group_example, tmp_path, snapshot_suffix="sls-native"
    )

    meas = root["measurements"]
    assert isinstance(meas, zarr.Group)
    assert sorted(meas.group_keys()) == ["orphan", "r0", "r1", "r2"]
    layout = meas.attrs["multiscales"]["layout"]  # type: ignore[index,call-overload]
    assert [entry["asset"] for entry in layout] == ["r0", "r1", "r2"]  # type: ignore[index]
    for level, shape in (("r0", (16, 20)), ("r1", (8, 10)), ("r2", (4, 5))):
        lst = meas[f"{level}/lst"]
        assert isinstance(lst, zarr.Array)
        assert lst.shape == shape, level
        assert lst.dtype == np.dtype("int16"), level
        assert lst.attrs["_FillValue"] == -32768, level
        assert "scale_factor" in lst.attrs, level

    time_stamp = root["conditions/time/time_stamp_i"]
    assert isinstance(time_stamp, zarr.Array)
    assert time_stamp.dtype == np.dtype("int64")
    assert time_stamp.attrs["units"] == "nanoseconds since 1970-01-01"


def test_slstr_rbt_conversion_matches_snapshot(
    s3_slstr_rbt_v3_group_example: pathlib.Path,
    tmp_path: pathlib.Path,
) -> None:
    """Snapshot test: converted SLSTR RBT structure must match committed golden file.

    The fixture is a Zarr v3 store built from a real CPM SLSTR L1 RBT product
    (`product:type` S03SLSRBT), shrunk to test sizes (0.5 km stripes 32x40, 1 km
    stripes 16x20). RBT gets no multiscales: `/measurements` only holds the eight
    per-view groups (each with its `orphan` child), copied as they are, and carries
    no `multiscales` attribute. Golden file: `<stem>-sls-native.json`.
    """
    root = _convert_and_compare_with_snapshot(
        s3_slstr_rbt_v3_group_example,
        tmp_path,
        snapshot_suffix="sls-native",
        consolidated_paths=("",),
    )

    views = ["anadir", "aoblique", "bnadir", "boblique", "fnadir", "foblique", "inadir", "ioblique"]
    meas = root["measurements"]
    assert isinstance(meas, zarr.Group)
    assert sorted(meas.group_keys()) == views
    assert "multiscales" not in meas.attrs
    for view in views:
        view_group = meas[view]
        assert isinstance(view_group, zarr.Group)
        assert "orphan" in view_group.group_keys(), view
    anadir_s1 = meas["anadir/s1_radiance_an"]
    assert isinstance(anadir_s1, zarr.Array)
    assert anadir_s1.shape == (32, 40)


def test_convert_olci_odd_dims_overview_no_conflicting_sizes(tmp_path: pathlib.Path) -> None:
    """Overview groups written from an odd-dimensioned swath must open without errors.

    Regression test for the off-by-one bug in reduce_swath where coordinate
    decimation via [::factor] produced ceil(N/factor) elements while
    coarsen(boundary="trim") produced floor(N/factor) for the radiance data.
    On an odd-column real OLCI product (4865 cols) this caused xr.open_dataset
    to raise ``ValueError: conflicting sizes for dimension 'columns'``.

    47x55 is odd in both dims at every level that gets reduced (r0, r1, r2), so
    each of the three FR reductions has to trim.
    """
    dt = _make_minimal_olci_datatree(product_type="S03OLCEFR", rows=47, cols=55, orphans=False)
    out = str(tmp_path / "odd_olci.zarr")
    convert_s3_optimized(dt, output_path=out)

    expected = {"r0": (47, 55), "r1": (23, 27), "r2": (11, 13), "r3": (5, 6)}
    for level, shape in expected.items():
        # Must not raise a conflicting-sizes error.
        with xr.open_dataset(
            out, engine="zarr", group=f"measurements/{level}", consolidated=False
        ) as ds:
            assert (ds.sizes["rows"], ds.sizes["columns"]) == shape, level
            for name in ("oa01_radiance", "latitude", "longitude"):
                assert ds[name].shape == shape, f"{level}/{name}"


_per_product = pytest.mark.parametrize(
    "make_datatree",
    [
        _make_minimal_olci_efr_datatree,
        _make_minimal_olci_err_datatree,
        _make_minimal_slstr_lst_datatree,
    ],
    ids=("efr", "err", "lst"),
)


def _arrays(out: str) -> dict[str, zarr.Array]:
    """Every array in the store at `out`, by path."""
    root = zarr.open_group(out, mode="r", use_consolidated=False)
    return {
        path: node for path, node in root.members(max_depth=None) if isinstance(node, zarr.Array)
    }


def _assert_same_values(out_a: str, out_b: str) -> None:
    """Both stores hold the same arrays with identical stored values."""
    arrays_a, arrays_b = _arrays(out_a), _arrays(out_b)
    assert set(arrays_a) == set(arrays_b)
    for path, arr in arrays_a.items():
        np.testing.assert_array_equal(arr[:], arrays_b[path][:], err_msg=path)


def _codec_names(arr: zarr.Array) -> list[str]:
    """Codec class names, including those nested in a sharding codec."""
    assert isinstance(arr.metadata, ArrayV3Metadata)
    names: list[str] = []
    for codec in arr.metadata.codecs:
        names.append(type(codec).__name__)
        names.extend(type(inner).__name__ for inner in getattr(codec, "codecs", ()))
    return names


@_per_product
def test_convert_s3_swath_has_no_spatial_or_proj_metadata(
    tmp_path: pathlib.Path, make_datatree: Callable[..., xr.DataTree]
) -> None:
    """A swath has no affine transform or CRS; it is geolocated by its 2-D lat/lon arrays.

    So no group or array under `measurements` carries `spatial:` or `proj:`
    attrs, multiscales is the only convention declared on `measurements`, and
    the level groups carry no attrs at all. (The root is not checked: real
    products bring their own root `proj:code`/`spatial:bbox`.)
    """
    out = str(tmp_path / "olci_geozarr.zarr")
    convert_s3_optimized(make_datatree(), output_path=out)

    meas = zarr.open_group(out, path="measurements", mode="r")
    nodes = [("measurements", meas)] + [
        (f"measurements/{path}", node) for path, node in meas.members(max_depth=None)
    ]
    offenders = [
        f"{path}: {key}"
        for path, node in nodes
        for key in node.attrs
        if key.startswith(("spatial:", "proj:"))
    ]
    assert offenders == []

    conventions = meas.attrs["zarr_conventions"]
    assert isinstance(conventions, list)
    assert len(conventions) == 1
    assert "multiscales" in conventions[0]["schema_url"]  # type: ignore[index,call-overload]

    levels = [k for k in meas.group_keys() if k not in _ORPHAN_GROUPS]
    assert levels
    for level in levels:
        assert dict(meas[level].attrs) == {}, level


@pytest.mark.parametrize("spatial_chunk", [16, None], ids=("chunk16", "default"))
def test_convert_olci_spatial_chunk_applied(
    tmp_path: pathlib.Path, spatial_chunk: int | None
) -> None:
    """Every array is chunked by `spatial_chunk` per dim, capped at the dim size, unsharded.

    Covers the pyramid levels (r3 at 5x6 is smaller than the chunk), the
    orphans (`removed_pixels`=2) and the tie-point grid (4 columns). The
    default (1024) exceeds the mock, so every array is a single chunk.
    """
    out = str(tmp_path / "olci_geozarr.zarr")
    kwargs = (
        {} if spatial_chunk is None else {"spatial_chunk": spatial_chunk, "enable_sharding": False}
    )
    convert_s3_optimized(_make_minimal_olci_efr_datatree(), output_path=out, **kwargs)

    chunk = spatial_chunk or 1024
    arrays = _arrays(out)
    assert "measurements/r3/oa01_radiance" in arrays
    for path, arr in arrays.items():
        assert arr.chunks == tuple(min(size, chunk) for size in arr.shape), path
        assert arr.shards is None, path


def test_convert_olci_enable_sharding(tmp_path: pathlib.Path) -> None:
    """With `enable_sharding`, every multi-chunk array is sharded around `spatial_chunk` inner chunks.

    Inner chunks are `spatial_chunk` capped at the dim size; shards cover the
    array rounded up to whole inner chunks. That includes the 2-D lat/lon of
    every pyramid level and copied group; only 1-D dimension coordinates
    (e.g. `removed_pixels`) and arrays that fit in one chunk stay unsharded. Sharding only changes the layout:
    the stored values equal those of the unsharded conversion.
    """
    sharded = str(tmp_path / "sharded.zarr")
    plain = str(tmp_path / "plain.zarr")
    dt = _make_minimal_olci_efr_datatree()
    convert_s3_optimized(dt, output_path=sharded, spatial_chunk=16, enable_sharding=True)
    convert_s3_optimized(dt, output_path=plain, spatial_chunk=16)

    unsharded: list[str] = []
    for path, arr in sorted(_arrays(sharded).items()):
        inner = tuple(min(size, 16) for size in arr.shape)
        assert arr.chunks == inner, path
        name = path.rsplit("/", 1)[-1]
        if arr.metadata.dimension_names == (name,):  # type: ignore[union-attr]
            continue
        if arr.shape == inner:
            # An array that fits in one chunk is not sharded (see #357).
            assert "ShardingCodec" not in _codec_names(arr), path
            continue
        if "ShardingCodec" not in _codec_names(arr):
            unsharded.append(path)
            continue
        assert arr.shards == tuple(
            -(-size // c) * c for size, c in zip(arr.shape, inner, strict=True)
        ), path
    assert unsharded == []
    _assert_same_values(sharded, plain)


@pytest.mark.parametrize(
    ("product_type", "levels"),
    [("S03OLCLFR", ["r0", "r1", "r2", "r3"]), ("S03OLCLRR", ["r0", "r1", "r2"])],
    ids=("lfr", "lrr"),
)
def test_convert_olci_l2_averages_bands_and_decimates_flags(
    tmp_path: pathlib.Path, product_type: str, levels: list[str]
) -> None:
    """L2 bands are fill-aware block-averaged; flags are never averaged.

    Regression for L2 overviews that were declared `average` but decimated,
    because `reduce_swath` only averaged the L1 radiance names: `rc681` (an
    L2 band from `OLCI_BANDS_BY_PRODUCT`) must be the mean of each 2x2 block,
    ignoring fill pixels. A bitmask must not be averaged: `lqsf` placed in
    `measurements` is stride-decimated, and the real product's `quality/lqsf`
    is copied bit-exact and gets no pyramid. The tree is raw (packed integers,
    CF values in `.attrs`), as the CLI opens products.
    """
    rows, cols = 40, 48
    rng = np.random.default_rng(0)
    swath = ("rows", "columns")
    fill = 65535

    rc681 = rng.integers(0, 6000, size=(rows, cols)).astype("uint16")
    rc681[::2, ::2] = fill  # one fill pixel in every 2x2 block
    rc681[:2, :2] = fill  # and one all-fill block
    lqsf = rng.integers(0, 2**32, size=(rows, cols), dtype="uint32")
    flag_attrs = {"flag_masks": [1, 2, 4, 8], "flag_meanings": "a b c d"}
    lat, lon = np.meshgrid(
        45.0 + 0.003 * np.arange(rows), 10.0 + 0.003 * np.arange(cols), indexing="ij"
    )

    dt = xr.DataTree()
    dt.attrs = {"stac_discovery": {"properties": {"product:type": product_type}}}
    dt["measurements"] = xr.DataTree(
        xr.Dataset(
            {
                "rc681": (swath, rc681, {"scale_factor": 1e-4, "_FillValue": fill}),
                "lqsf": (swath, lqsf, flag_attrs),
            },
            coords={
                "latitude": (swath, lat, {"standard_name": "latitude"}),
                "longitude": (swath, lon, {"standard_name": "longitude"}),
            },
        )
    )
    dt["quality"] = xr.DataTree(xr.Dataset({"lqsf": (swath, lqsf, flag_attrs)}))

    out = str(tmp_path / "olci_l2.zarr")
    convert_s3_optimized(dt, output_path=out)
    root = zarr.open_group(out, mode="r")

    def read(path: str) -> np.ndarray:
        arr = root[path]
        assert isinstance(arr, zarr.Array), path
        return np.asarray(arr[:])

    meas = root["measurements"]
    assert isinstance(meas, zarr.Group)
    assert sorted(meas.group_keys()) == levels
    assert meas.attrs["multiscales"]["resampling_method"] == "average"  # type: ignore[index,call-overload]

    r1_rc681 = read("measurements/r1/rc681")
    masked = np.where(rc681 == fill, np.nan, rc681.astype("float64"))
    block_mean = np.nanmean(masked.reshape(rows // 2, 2, cols // 2, 2), axis=(1, 3))
    expected = np.where(np.isnan(block_mean), fill, np.round(block_mean)).astype("uint16")
    np.testing.assert_array_equal(r1_rc681, expected)
    assert r1_rc681[0, 0] == fill
    # Decimation would have kept the fill pixel at [::2, ::2] everywhere.
    assert (r1_rc681[1:, 1:] != fill).all()

    for level, step in zip(levels[1:], (2, 4, 8), strict=False):
        observed = read(f"measurements/{level}/lqsf")
        np.testing.assert_array_equal(observed, lqsf[::step, ::step], err_msg=level)

    np.testing.assert_array_equal(read("quality/lqsf"), lqsf)
