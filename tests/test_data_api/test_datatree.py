"""Tests for the DataTree view of a Zarr V3 hierarchy (`group_spec_from_datatree`)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import pytest
import xarray as xr

from eopf_geozarr.data_api.datatree import group_spec_from_datatree

if TYPE_CHECKING:
    import pathlib

#: Variables of each kind a Sentinel-2 tree can hold, built in memory.
_VARIABLES: dict[str, xr.Variable] = {
    "float_undeclared": xr.Variable(("y",), np.arange(3, dtype="float32")),
    "float_declared": xr.Variable(
        ("y",), np.arange(3, dtype="float32"), encoding={"_FillValue": np.float32(101)}
    ),
    "float_declared_raw": xr.Variable(
        ("y",), np.arange(3, dtype="float32"), attrs={"_FillValue": np.float32(101)}
    ),
    "integer": xr.Variable(("y",), np.arange(3, dtype="uint8")),
    "integer_declared": xr.Variable(
        ("y",), np.arange(3, dtype="uint8"), encoding={"_FillValue": 255}
    ),
    "packed": xr.Variable(
        ("y",),
        np.array([0.1, 0.2, np.nan]),
        encoding={"dtype": "uint16", "scale_factor": 0.0001, "add_offset": -0.1, "_FillValue": 0},
    ),
    "fixed_strings": xr.Variable(("y",), np.array(["ab", "c", "def"])),
    "variable_strings": xr.Variable(("y",), np.array(["ab", "c", "def"], dtype=object)),
    "fixed_bytes": xr.Variable(("y",), np.array([b"ab", b"c", b"def"])),
    "datetimes": xr.Variable(("y",), np.array([0, 1, 2], dtype="datetime64[ns]")),
    "booleans": xr.Variable(("y",), np.array([True, False, True])),
    "attributes": xr.Variable(
        ("y",), np.arange(3, dtype="int16"), attrs={"long_name": "a name", "valid_max": 7}
    ),
}


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", sorted(_VARIABLES))
def test_view_describes_what_xarray_writes(name: str, tmp_path: pathlib.Path) -> None:
    """
    The view of an in-memory variable holds the data type, fill value,
    dimension names, shape and attributes of the document xarray's Zarr V3
    writer stores for it, except that a `_FillValue` attribute appears only
    where the variable declares one (in its encoding, or, read raw, in its
    attributes): the writer gives every float that declares none a NaN
    `_FillValue`.
    """
    variable = _VARIABLES[name]
    tree = xr.DataTree(xr.Dataset({name: variable}))
    tree.to_zarr(tmp_path / "tree.zarr", zarr_format=3, consolidated=False)
    written = json.loads((tmp_path / "tree.zarr" / name / "zarr.json").read_text())

    viewed = group_spec_from_datatree(tree).members[name].model_dump(mode="json")
    expected_attributes = dict(written["attributes"])
    declared = "_FillValue" in variable.encoding or "_FillValue" in variable.attrs
    if not declared and variable.dtype.kind == "f":
        expected_attributes.pop("_FillValue")
    assert viewed["attributes"] == expected_attributes
    for field in ("data_type", "fill_value", "dimension_names", "shape"):
        assert viewed[field] == written[field], field
