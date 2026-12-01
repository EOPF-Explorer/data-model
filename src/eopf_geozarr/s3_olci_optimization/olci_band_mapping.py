"""Band definitions for Sentinel-3 OLCI L1 EFR/ERR and L2 LFR/LRR.

OLCI L1 has 21 radiance bands (Oa01..Oa21), all delivered at the same
resolution (~300 m FR, ~1200 m RR) on a single swath grid. The L2
products carry derived bands on the same swath grid.
"""

from dataclasses import dataclass

from eopf_geozarr.conversion.utils import SType

RADIANCE_DTYPE = "uint16"

# Band index -> central wavelength in nm (OLCI Oa01..Oa21).
OLCI_L1_WAVELENGTHS_NM: tuple[float, ...] = (
    400.0,
    412.5,
    442.5,
    490.0,
    510.0,
    560.0,
    620.0,
    665.0,
    673.75,
    681.25,
    708.75,
    753.75,
    761.25,
    764.375,
    767.5,
    778.75,
    865.0,
    885.0,
    900.0,
    940.0,
    1020.0,
)

OLCI_L1_BANDS: tuple[str, ...] = tuple(f"oa{i:02d}_radiance" for i in range(1, 22))

#: Measurement bands of the OLCI L2 land products (LFR/LRR).
OLCI_L2_BANDS: tuple[str, ...] = ("gifapar", "iwv", "otci", "rc681", "rc865")

#: Bands that get fill-aware block averaging in the overviews, per product type.
OLCI_BANDS_BY_PRODUCT: dict[SType, tuple[str, ...]] = {
    SType.EFR: OLCI_L1_BANDS,
    SType.ERR: OLCI_L1_BANDS,
    SType.LFR: OLCI_L2_BANDS,
    SType.LRR: OLCI_L2_BANDS,
}

#: One band per OLCI product family, used as a structural marker when a tree
#: declares no ``product:type`` (L1: first radiance band, L2: first L2 band).
OLCI_MARKER_BANDS: tuple[str, ...] = (OLCI_L1_BANDS[0], OLCI_L2_BANDS[0])


@dataclass(frozen=True)
class OlciBandInfo:
    """Spectral characterization of a single OLCI radiance band."""

    name: str
    data_type: str
    wavelength_center: float  # nanometers


OLCI_L1_BAND_INFO: dict[str, OlciBandInfo] = {
    name: OlciBandInfo(name=name, data_type=RADIANCE_DTYPE, wavelength_center=wl)
    for name, wl in zip(OLCI_L1_BANDS, OLCI_L1_WAVELENGTHS_NM, strict=True)
}
