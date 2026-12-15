"""
A GroupSpec-shaped view of an xarray DataTree.

`group_spec_from_datatree` is the DataTree analogue of reading a Zarr V3 store
with `eopf_geozarr.zarr_io.read_documents` and
`pydantic_zarr.v3.GroupSpec.from_stored_metadata_json`: it extracts the
metadata plane of a DataTree — named members, shapes, data types, dimension
names and attributes — as the Zarr V3 documents xarray's own zarr writer would
store. A typed input model (such as the Sentinel-2 `Sentinel2Root`) can then
validate a tree exactly as it validates a store, without materializing the
tree to a scratch store first.

The documents describe the variables as *stored*, not as decoded: every
variable goes through xarray's `encode_zarr_variable` (CF packing applied,
`_FillValue` masked, dtypes cast), with the storage-layout encoding keys a
tree read from a store carries (chunks, compressors, a `serializer`, ...)
dropped first, so no source-store layout leaks into the documents. The
storage fields of the emitted array documents are neutral for the same
reason: one chunk, the little-endian `bytes` codec and nothing else.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from pydantic_zarr.v3 import ArraySpec, GroupSpec
from xarray.backends.zarr import FillValueCoder, encode_zarr_attr_value, encode_zarr_variable
from xarray.coding.strings import check_vlen_dtype
from xarray.conventions import encode_dataset_coordinates
from zarr.core.dtype import VariableLengthBytes, VariableLengthUTF8, parse_data_type

if TYPE_CHECKING:
    import xarray as xr
    from pydantic_zarr.v3 import AnyArraySpec, AnyGroupSpec, FillValue
    from zarr.core.dtype import TBaseDType, TBaseScalar, ZDType

#: Per-variable encoding keys that tie a variable to its source store's zarr
#: format and layout; everything else (dtype, CF packing, fill) is kept.
ZARR_STORAGE_ENCODING_KEYS = (
    "chunks",
    "preferred_chunks",
    "compressor",
    "compressors",
    "filters",
    "serializer",
    "shards",
)


def encoded_variable(name: str, variable: xr.Variable) -> xr.Variable:
    """
    The variable as xarray's zarr writer would store it: CF-encoded (packed
    dtype, `_FillValue` applied, attributes serialized), with the
    storage-layout encoding keys dropped so the layout of the store the tree
    was read from does not leak through.
    """
    cleaned = variable.copy(deep=False)
    cleaned.encoding = {
        key: value
        for key, value in cleaned.encoding.items()
        if key not in ZARR_STORAGE_ENCODING_KEYS
    }
    return encode_zarr_variable(cleaned, name=name)


def _zarr_data_type(
    dtype: np.dtype,
) -> VariableLengthUTF8 | VariableLengthBytes | ZDType[TBaseDType, TBaseScalar]:
    """
    The Zarr V3 data type xarray's writer stores for an encoded variable's
    numpy data type. An object array of variable-length strings (or bytes),
    which xarray marks on the dtype, is stored as `string` (or
    `variable_length_bytes`); numpy alone cannot tell zarr-python which.
    """
    vlen = check_vlen_dtype(dtype)
    if vlen is str:
        return VariableLengthUTF8()
    if vlen is bytes:
        return VariableLengthBytes()
    return parse_data_type(dtype, zarr_format=3)


def _stored_fill_value(name: str, encoded: xr.Variable) -> FillValue:
    """
    The Zarr V3 fill value xarray's writer stores for an encoded variable, in
    the JSON form zarr-python writes for its data type: the `fill_value` a
    tree read from a Zarr V3 store keeps in its encoding, else NaN for
    floating-point data, else the data type's default (zero, or empty).
    """
    zdtype = _zarr_data_type(encoded.dtype)
    fill = encoded.encoding.get("fill_value")
    if fill is None and encoded.dtype.kind == "f":
        fill = np.nan
    scalar = zdtype.default_scalar() if fill is None else zdtype.cast_scalar(fill)
    stored = zdtype.to_json_scalar(scalar, zarr_format=3)
    if not isinstance(stored, bool | int | float | str):
        msg = f"The fill value of variable {name!r} is not storable in a document: {fill!r}"
        raise TypeError(msg)
    return stored


def array_spec_from_variable(name: str, variable: xr.Variable) -> AnyArraySpec:
    """
    The Zarr V3 array document describing one variable as stored: the encoded
    data type and attributes (the `_FillValue` attribute in xarray's stored
    spelling, base64 for floats, where the variable declares one), the
    dimension names, the fill value xarray's writer stores, and neutral
    storage fields.
    """
    encoded = encoded_variable(name, variable)
    # xarray's encoder gives a float variable that declares no nodata a NaN
    # `_FillValue`; the view keeps only a declared one, which the converter
    # reads, so that a missing declaration stays distinguishable from NaN
    declared = "_FillValue" in variable.encoding or "_FillValue" in variable.attrs
    attributes: dict[str, object] = {}
    for key, value in encoded.attrs.items():
        if key == "_FillValue":
            if value is None or not declared:
                continue
            attributes[str(key)] = FillValueCoder.encode(value, encoded.dtype)
        else:
            attributes[str(key)] = encode_zarr_attr_value(value)
    # create_default supplies the one-chunk grid, the `/` chunk key encoding
    # and the little-endian bytes codec
    return ArraySpec.create_default(
        attributes=attributes,
        shape=tuple(encoded.shape),
        data_type=_zarr_data_type(encoded.dtype).to_json(zarr_format=3),
        fill_value=_stored_fill_value(name, encoded),
        dimension_names=tuple(str(dim) for dim in encoded.dims),
    )


def group_spec_from_datatree(tree: xr.DataTree) -> AnyGroupSpec:
    """
    The DataTree analogue of reading a Zarr V3 store's documents into a
    `GroupSpec` (`GroupSpec.from_stored_metadata_json(read_documents(group))`):
    the tree's metadata plane as a Zarr V3 `GroupSpec`, each node a group
    document (its own attributes and variables only — inherited coordinates
    stay with their ancestor, as a written store keeps them).
    """
    dataset = tree.to_dataset(inherit=False)
    variables, group_attrs = encode_dataset_coordinates(dataset)
    members: dict[str, AnyArraySpec | AnyGroupSpec] = {
        str(name): array_spec_from_variable(str(name), variable)
        for name, variable in variables.items()
    }
    for child_name, child in tree.children.items():
        members[str(child_name)] = group_spec_from_datatree(child)
    attributes = {str(key): encode_zarr_attr_value(value) for key, value in group_attrs.items()}
    return GroupSpec(attributes=attributes, members=members)
