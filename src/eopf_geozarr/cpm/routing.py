"""Pipeline routing for DataTree products handed to the GeoZarr driver for EOPF CPM.

CPM products carry their identity in the ``stac_discovery`` root attributes
(see ``StacProductConvention`` in eopf-cpm), so routing prefers the declared
``product:type`` and only falls back to structural inspection when the
attribute is absent. Routing must work on any ``xarray.DataTree`` regardless
of backend: trees produced by the CPM SAFE reader are built in memory and
have no backing zarr store to introspect.

This module deliberately has no dependency on the ``eopf`` package so it can
be imported and tested without eopf-cpm installed.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    import xarray as xr

PipelineName = Literal["s2-optimized", "s3-optimized", "generic", "generic-rechunker"]

#: CPM product types routed to the Sentinel-2 optimized pipeline. Deliberately
#: only the L1C/L2A imagery products: other MSI product types (S02MSIL0_,
#: S02MSIRAW, ...) do not have the reflectance pyramid structure the optimized
#: pipeline expects.
S2_PRODUCT_TYPE_PREFIXES = ("S02MSIL1C", "S02MSIL2A")

#: CPM product types routed to the Sentinel-3 OLCI optimized pipeline: the
#: L1 EFR/ERR radiance products and the L2 LFR/LRR land products. All four
#: keep their bands on the multiscales generated in  in ``measurements`` on the native swath grid; the
#: bands averaged per product are in ``olci_band_mapping.OLCI_BANDS_BY_PRODUCT``.
S3_PRODUCT_TYPE_PREFIXES = (
    "S03OLCEFR",
    "S03OLCERR",
    "S03OLCLFR",
    "S03OLCLRR",
    "S03SLSLST",
    "S03SLSRBT",
)

#: Native Sentinel-2 resolution groups expected under measurements/reflectance.
_S2_NATIVE_RESOLUTIONS = frozenset({"r10m", "r20m", "r60m"})

#: One band per OLCI product family (L1 radiance, L2 land), used as a cheap
#: structural marker for the fallback detector. Matches ``OLCI_MARKER_BANDS``
#: in ``s3_olci_optimization.olci_band_mapping``, duplicated here (rather than
#: imported) to keep this module import-light and independently testable.
_S3_MARKER_BANDS = ("oa01_radiance", "gifapar", "s1_radiance_an", "lst")
_RBT_MARKER_GROUP = "anadir"


def product_type_of(dtree: xr.DataTree) -> str | None:
    """
    Return the CPM product type declared in the root STAC attributes, if any.

    Parameters
    ----------
    dtree : xr.DataTree
        Product root node.

    Returns
    -------
    str | None
        The value of ``stac_discovery.properties["product:type"]`` (e.g.
        ``"S02MSIL1C"``), or None when the attribute chain is absent.
    """
    stac = dtree.attrs.get("stac_discovery")
    if not isinstance(stac, Mapping):
        return None
    properties = stac.get("properties")
    if not isinstance(properties, Mapping):
        return None
    product_type = properties.get("product:type")
    if isinstance(product_type, str):
        return product_type
    return None


def looks_like_sentinel2(dtree: xr.DataTree) -> bool:
    """
    Report whether a DataTree looks like a Sentinel-2 L1C/L2A product.

    The declared CPM product type wins when present; otherwise the tree is
    inspected for the native ``measurements/reflectance/r{10,20,60}m`` groups.

    Parameters
    ----------
    dtree : xr.DataTree
        Product root node.

    Returns
    -------
    bool
    """
    product_type = product_type_of(dtree)
    if product_type is not None:
        return product_type.startswith(S2_PRODUCT_TYPE_PREFIXES)

    measurements = dtree.children.get("measurements")
    if measurements is None:
        return False
    reflectance = measurements.children.get("reflectance")
    if reflectance is None:
        return False
    return set(reflectance.children) >= _S2_NATIVE_RESOLUTIONS


def looks_like_sentinel3(dtree: xr.DataTree) -> bool:
    """
    Report whether a DataTree looks like a Sentinel-3 OLCI L1 EFR/ERR or L2 LFR/LRR product.

    The declared CPM product type wins when present; otherwise the tree is
    inspected for a native flat marker band (``measurements/oa01_radiance``
    for L1, ``measurements/gifapar`` for L2), the same structural markers
    :func:`eopf_geozarr.s3_olci_optimization.olci_converter.is_sentinel3_olci_dataset`
    uses, checked directly on the DataTree so this works on in-memory trees
    with no backing zarr store. Unlike the Sentinel-2 pyramid groups, the
    marker is a *data variable* of the ``measurements`` node (a zarr array
    member of that group), not a child node.

    Parameters
    ----------
    dtree : xr.DataTree
        Product root node.

    Returns
    -------
    bool
    """
    product_type = product_type_of(dtree)
    if product_type is not None:
        return product_type.startswith(S3_PRODUCT_TYPE_PREFIXES)

    measurements = dtree.children.get("measurements")
    if measurements is None:
        return False

    # RBT case which has 'anadir' as child and no data_vars
    data_vars = measurements.data_vars
    rbt_group = measurements.children.get(_RBT_MARKER_GROUP)
    if len(data_vars) == 0 and rbt_group is not None:
        return any(band in rbt_group.data_vars for band in _S3_MARKER_BANDS)
    return any(band in data_vars for band in _S3_MARKER_BANDS)


def select_pipeline(
    dtree: xr.DataTree,
    *,
    force: PipelineName | None = None,
) -> PipelineName:
    """
    Select the conversion pipeline for a product.

    Parameters
    ----------
    dtree : xr.DataTree
        Product root node.
    force : PipelineName, optional
        When given, short-circuits auto-detection and returns this pipeline
        unconditionally. None (default) auto-detects: Sentinel-2 first,
        then Sentinel-3, falling back to the generic pipeline.

    Returns
    -------
    PipelineName
        ``"s2-optimized"``, ``"s3-olci-optimized"``, or ``"generic"``.
    """
    if force is not None:
        return force
    if looks_like_sentinel2(dtree):
        return "s2-optimized"
    if looks_like_sentinel3(dtree):
        return "s3-optimized"
    return "generic"
