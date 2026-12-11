"""Tests for the Zarr encoding helpers in `eopf_geozarr.conversion.utils`."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import xarray as xr
import zarr

from eopf_geozarr.conversion.utils import (
    build_dataarray_encoding,
    create_uniform_encoding,
    rechunk_dataset_for_encoding,
)

if TYPE_CHECKING:
    from eopf_geozarr.data_api.geozarr.types import XarrayDataArrayEncoding


def _chunked(
    shape: tuple[int, ...], chunks: tuple[int, ...], dims: tuple[str, ...] | None = None
) -> xr.DataArray:
    dims = dims or tuple(f"d{i}" for i in range(len(shape)))
    da = xr.DataArray(np.zeros(shape, dtype="float32"), dims=dims)
    return da.chunk(dict(zip(dims, chunks, strict=True)))


@pytest.mark.parametrize(
    ("shape", "chunks", "expected_chunks"),
    [
        # Chunk shape equals the array shape: a single chunk.
        pytest.param((2, 4), (2, 4), (2, 4), id="2d-exact-fit"),
        # Requested chunk is larger than the array: dask clips it to the shape.
        pytest.param((2, 4), (1000, 1000), (2, 4), id="2d-chunk-larger-than-array"),
        # Small metadata-like grid, typical of conditions/geometry arrays.
        pytest.param((23, 23), (1024, 1024), (23, 23), id="2d-angle-grid"),
        pytest.param((10,), (10,), (10,), id="1d"),
        pytest.param((3, 5, 7), (3, 5, 7), (3, 5, 7), id="3d"),
        # Length-1 dimensions must not trigger sharding.
        pytest.param((1, 1), (1, 1), (1, 1), id="single-element"),
    ],
)
def test_single_chunk_array_is_not_sharded(
    shape: tuple[int, ...], chunks: tuple[int, ...], expected_chunks: tuple[int, ...]
) -> None:
    """An array held in one chunk gets no shard, even with sharding enabled."""
    result = build_dataarray_encoding(_chunked(shape, chunks), enable_sharding=True)

    assert "shards" in result
    assert result["shards"] is None
    # The chunk encoding and compressor are still set for the unsharded array.
    assert result.get("chunks") == expected_chunks
    compressors = result.get("compressors")
    assert compressors is not None
    assert len(compressors) == 1


@pytest.mark.parametrize(
    ("shape", "chunks", "expected_shards"),
    [
        # Split along one dimension only: still sharded, over the whole array.
        pytest.param((2, 4), (2, 2), (2, 4), id="split-along-last-dim"),
        pytest.param((4, 2), (2, 2), (4, 2), id="split-along-first-dim"),
        # Array one element larger than the chunk: smallest case that shards.
        pytest.param((1025, 10), (1024, 10), (2048, 10), id="one-element-over"),
        # Real S2 10 m tile: 1830 is rounded up to a whole number of 1024-chunks.
        pytest.param((1830, 1830), (1024, 1024), (2048, 2048), id="s2-1830"),
        # Shape is an exact multiple of the chunk: no padding needed.
        pytest.param((2048, 2048), (1024, 1024), (2048, 2048), id="exact-multiple"),
        pytest.param((100,), (30,), (120,), id="1d"),
        pytest.param((3, 100, 7), (3, 30, 7), (3, 120, 7), id="3d-split-along-middle-dim"),
    ],
)
def test_multi_chunk_array_is_sharded_over_whole_array(
    shape: tuple[int, ...], chunks: tuple[int, ...], expected_shards: tuple[int, ...]
) -> None:
    """An array spanning several chunks still gets one shard covering the whole array."""
    result = build_dataarray_encoding(_chunked(shape, chunks), enable_sharding=True)

    shards = result.get("shards")
    chunks_ = result.get("chunks")
    assert shards == expected_shards
    assert shards is not None
    assert chunks_ is not None
    # Each shard holds a whole number of chunks along every dimension.
    assert all(s % c == 0 for s, c in zip(shards, chunks_, strict=True))


@pytest.mark.parametrize(
    ("shape", "chunks"),
    [
        pytest.param((2, 4), (2, 4), id="single-chunk"),
        pytest.param((1830, 1830), (1024, 1024), id="multi-chunk"),
    ],
)
def test_sharding_disabled_never_shards(shape: tuple[int, ...], chunks: tuple[int, ...]) -> None:
    result = build_dataarray_encoding(_chunked(shape, chunks), enable_sharding=False)

    assert "shards" in result
    assert result["shards"] is None


def test_unchunked_array_raises() -> None:
    """The fit check relies on dask chunks, which must be set beforehand."""
    with pytest.raises(ValueError, match="not chunked"):
        build_dataarray_encoding(xr.DataArray(np.zeros((2, 4)), dims=("y", "x")))


def test_shard_along_band_dimension_for_large_array() -> None:
    """With `shard_along_smallest_dimension`, each band gets its own whole-array shard."""
    var = _chunked((2, 300, 500), (2, 128, 128), dims=("polarization", "y", "x"))

    result = build_dataarray_encoding(
        var, enable_sharding=True, shard_along_smallest_dimension=True
    )

    assert result.get("chunks") == (1, 128, 128)
    assert result.get("shards") == (1, 384, 512)


def test_create_uniform_encoding_skips_0dim_coord_array() -> None:
    """0-dim coordinate arrays (such as spatial_ref) should be omitted from the application of `build_dataarray_encoding()`"""
    ds = xr.Dataset(
        data_vars={"band": (("x",), np.zeros(10))},
        coords={
            "x": np.arange(10),
            "spatial_ref": ((), 0),
        },
    ).chunk({"x": 10})

    encoding = create_uniform_encoding(ds, enable_sharding=True, chunk_and_shard_coords=True)
    assert encoding["spatial_ref"] == {"compressors": ()}


def test_create_uniform_encoding_mixes_sharded_and_unsharded_variables() -> None:
    """In one dataset, only the variables spanning several chunks are sharded."""
    ds = xr.Dataset(
        {
            "large": (("y", "x"), np.zeros((1830, 1830), dtype="float32")),
            "small": (("ay", "ax"), np.zeros((23, 23), dtype="float32")),
        }
    ).chunk({"y": 1024, "x": 1024, "ay": 23, "ax": 23})

    encoding = create_uniform_encoding(ds, enable_sharding=True)

    small = encoding["small"]
    assert encoding["large"].get("shards") == (2048, 2048)
    assert "shards" in small
    assert small["shards"] is None


_SCALE_FACTOR = 0.01
_ADD_OFFSET = 0.0


def _packed_band(dtype: str, nodata: int | None, *, form: str) -> xr.DataArray:
    """A 4x4 CF-packed band with one nodata pixel and one valid 0 pixel.

    `form` is how the nodata is declared on input:
    * "eopf_attr": raw integers, nodata only in the EOPF `fill_value` attribute
      (CPM SAFE reader / Zarr v3 products opened with `mask_and_scale=False`).
    * "cf_attr": raw integers, nodata in the CF `_FillValue` attribute.
    * "decoded": decoded floats with NaN for nodata, CF values in `.encoding`
      (products opened with `mask_and_scale=True`, as the CLI does).
    """
    info = np.iinfo(dtype)
    raw = np.full((4, 4), 7, dtype=dtype)
    raw[0, 1] = 0  # a valid 0: must not be read as nodata
    if nodata is not None:
        raw[0, 0] = nodata
    elif info.min < 0:
        raw[0, 0] = info.min  # no nodata declared: an ordinary value

    if form == "decoded":
        values = raw * _SCALE_FACTOR + _ADD_OFFSET
        if nodata is not None:
            values = np.where(raw == nodata, np.nan, values)
        da = xr.DataArray(values, dims=("y", "x"))
        da.encoding = {
            "scale_factor": _SCALE_FACTOR,
            "add_offset": _ADD_OFFSET,
            "dtype": np.dtype(dtype),
        }
        if nodata is not None:
            da.encoding["_FillValue"] = nodata
        return da

    attrs: dict[str, Any] = {"scale_factor": _SCALE_FACTOR, "add_offset": _ADD_OFFSET}
    if nodata is not None:
        attrs["fill_value" if form == "eopf_attr" else "_FillValue"] = nodata
    return xr.DataArray(raw, dims=("y", "x"), attrs=attrs)


@pytest.mark.parametrize("form", ["eopf_attr", "cf_attr", "decoded"])
@pytest.mark.parametrize(
    ("dtype", "nodata"),
    [
        ("uint16", 0),  # S2 reflectance: the zarr default happens to be right
        ("uint16", 65535),  # S3 OLCI radiance
        ("uint8", 255),  # S3 OLCI radiance uncertainty
        ("int32", -2147483648),  # S3 OLCI angles (oaa, saa)
        ("uint16", 1000),  # arbitrary value inside the valid range
    ],
    ids=["u16-0", "u16-65535", "u8-255", "i32-min", "u16-1000"],
)
def test_packed_nodata_sets_zarr_fill_value(dtype: str, nodata: int, form: str) -> None:
    """ESA-packed variables store their nodata as both the CF `_FillValue` and the zarr `fill_value`.

    The zarr `fill_value` must not fall back to the dtype default (0): for a
    nodata other than 0, readers that use it (zarr-python, GDAL) would treat
    valid 0 pixels as nodata and the real nodata pixels as valid.
    """
    ds = xr.Dataset({"band": _packed_band(dtype, nodata, form=form)}).chunk({"y": 2, "x": 2})

    encoding: dict[str, XarrayDataArrayEncoding] = create_uniform_encoding(
        ds, enable_sharding=False, scale_offset_codec=False
    )

    # 1. Encoding passed to `to_zarr`: both keys, same value.
    assert "_FillValue" in encoding["band"]
    assert "fill_value" in encoding["band"]
    assert encoding["band"]["_FillValue"] == nodata
    assert encoding["band"]["fill_value"] == nodata

    # 2. On disk: same nodata at the zarr level and in the CF attribute; the
    #    data stay packed integers, and the EOPF attribute does not survive.
    stored = rechunk_dataset_for_encoding(ds, encoding).to_zarr(
        {}, encoding=encoding, zarr_format=3
    )
    arr = stored.zarr_group["band"]
    assert isinstance(arr, zarr.Array)
    assert arr.dtype == np.dtype(dtype)
    assert arr.metadata.fill_value == nodata
    assert arr.attrs["_FillValue"] == nodata
    assert "fill_value" not in arr.attrs

    # 3. Values: the nodata pixel is stored as nodata, the valid 0 as 0.
    raw = np.asarray(arr[:])
    assert raw[0, 0] == nodata
    assert raw[0, 1] == 0


@pytest.mark.parametrize("dtype", ["uint16", "int32"])
def test_packed_without_nodata_leaves_zarr_fill_value_unset(dtype: str) -> None:
    """With no declared nodata, neither key is set: no nodata value is invented."""
    ds = xr.Dataset({"band": _packed_band(dtype, None, form="eopf_attr")}).chunk({"y": 2, "x": 2})

    encoding = create_uniform_encoding(ds, enable_sharding=False, scale_offset_codec=False)

    assert "_FillValue" not in encoding["band"]
    assert "fill_value" not in encoding["band"]
