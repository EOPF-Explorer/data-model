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

#: CPM product types routed to the Sentinel-3 optimized pipeline: the OLCI
#: L1 EFR/ERR radiance and L2 LFR/LRR land products, and the SLSTR L1 RBT and
#: L2 LST products. OLCI and LST get a multiscale pyramid in ``measurements``
#: on the native swath grid (OLCI bands averaged per product are in
#: ``olci_band_mapping.OLCI_BANDS_BY_PRODUCT``); RBT keeps its per-view
#: ``measurements/<view>`` groups without multiscales.
S3_PRODUCT_TYPE_PREFIXES = (
    "S03OLCEFR",
    "S03OLCERR",
    "S03OLCLFR",
    "S03OLCLRR",
    "S03SLSLST",
    "S03SLSRBT",
)
#: CPM product types rejected by :func:`_is_product_type_supported`, their conversion is blocked by known CPM bugs.
UNSUPPORTED_PRODUCT_TYPES = ("S03SLSFRP", "S01SIWOCN", "S01SEWOCN", "S01SWVOCN", "S01SSMOCN")

#: Native Sentinel-2 resolution groups expected under measurements/reflectance.
_S2_NATIVE_RESOLUTIONS = frozenset({"r10m", "r20m", "r60m"})

#: One band per Sentinel-3 product family, used as a cheap structural marker
#: for the fallback detector: OLCI L1 radiance and L2 land (matching
#: ``OLCI_MARKER_BANDS`` in ``s3_optimization.olci_band_mapping``, duplicated
#: here rather than imported to keep this module import-light and
#: independently testable), SLSTR RBT (looked up in ``measurements/anadir``,
#: see ``_RBT_MARKER_GROUP``) and SLSTR LST.
_S3_MARKER_BANDS = ("oa01_radiance", "gifapar", "s1_radiance_an", "lst")
_RBT_MARKER_GROUP = "anadir"


def check_product_type_supported(product_type: str | None) -> None:
    """
    Checks if the product_type is in the global variable of unsupported products.

    Raises
    ------
    ValueError
        When the declared product type is in ``UNSUPPORTED_PRODUCT_TYPES``.
    """
    if product_type in UNSUPPORTED_PRODUCT_TYPES:
        raise ValueError(
            f"Not supporting {product_type} as its processing is limited by CPM bugs. "
            f"These not supported product_types include {UNSUPPORTED_PRODUCT_TYPES}"
        )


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
    Report whether a DataTree looks like a supported Sentinel-3 product.

    Supported are OLCI L1 EFR/ERR and L2 LFR/LRR, and SLSTR L1 RBT and L2 LST
    (see ``S3_PRODUCT_TYPE_PREFIXES``). The declared CPM product type wins when
    present; otherwise the tree is inspected for a native flat marker band
    (``_S3_MARKER_BANDS``): ``measurements/oa01_radiance`` for OLCI L1,
    ``measurements/gifapar`` for OLCI L2, ``measurements/lst`` for LST, and
    ``measurements/anadir/s1_radiance_an`` for RBT, whose ``measurements``
    group only holds per-view child groups. The OLCI markers are the ones
    :func:`eopf_geozarr.s3_optimization.s3_converter.is_sentinel3_olci_dataset`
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
        When given, skips auto-detection and returns this pipeline. Every
        forced pipeline except ``"generic"`` still has to pass the
        product-type check. None (default) auto-detects: Sentinel-2 first,
        then Sentinel-3, falling back to the generic pipeline.

    Returns
    -------
    PipelineName
        ``"s2-optimized"``, ``"s3-optimized"``, or ``"generic"`` (or ``force``
        when given, which may also be ``"generic-rechunker"``).

    Raises
    ------
    ValueError
        When the declared product type is in ``UNSUPPORTED_PRODUCT_TYPES``
        and ``force`` is not ``"generic"``.
    """
    # stricter enforcment of allowing only None or generic through without a product_type_check
    if force == "generic":
        return force

    # checking everything else for a valid product_type
    product_type = product_type_of(dtree)
    if product_type is not None:
        check_product_type_supported(product_type=product_type)

    # force should NOT uncoditionally return, so its triggered before the product_type validation
    if force is not None:
        return force

    if looks_like_sentinel2(dtree):
        return "s2-optimized"
    if looks_like_sentinel3(dtree):
        return "s3-optimized"
    return "generic"
