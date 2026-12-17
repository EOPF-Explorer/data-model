---
title: Product Structure
description: EOPF Geozarr product structure and design choices for all Sentinel-1, Sentinel-2, and Sentinel-3 products. 
---

# Product Structure

This documentation page tracks the output structure and associated rules of all products converted within the `eopf-geozarr` repository. Several previous issues are aggregated and unified here, to provide a singular point of reference for exporting this info to other docs etc. Additionally, this issue opens the discussion for users to investigate product structure and associate decisions made with individual issues/PRs.

Individual data tree representations of sample data products are provided as comments to this issue.

## Product Decisions & Rules

Throughout this repo several issues deal with defining the product structure, which involves:
- adherence to the geozarr specifications
- group consolidation
- chunking, sharding, and compression of arrays (data variables and coordinates)
- data encoding

### `geozarr` specification

One aim of this repo is to add the geozarr spec to eopf products, more info on the spec itself: https://github.com/zarr-developers/geozarr-spec

1. `spatial` and `proj` are added at the product root to denominate the products `bbox` in WGS84.
2. `spatial` and `proj` are added on each gridded and georeferenced `zarr group`.
3. `multiscales` are added to the `measurements` of gridded datasets (Sentinel-2) and to the `measurements` of non-gridded datasets where the `mutliscales` can remain in the native swath (most Sentinel-3 products). `mutliscales` can also be added to non-`measurement` groups.

### zarr `consolidated_metadata`

Discussion in: https://github.com/EOPF-Explorer/data-model/issues/291

1. Every group, which is a root **or** subroot is consolidated.
2. Every group, which is exposed as a STAC asset by href, is consolidated.

### Chunking, Sharding, and Compression

All arrays in the zarr store (both coordinates, except xindexed xarray coordinates, and data variables) will undergo the same chunking, sharding, and compression pipeline:
- A uniform rechunking **can** be applied via the conversion arguments (e.g.: `spatial_chunk=1024` -> `1024x1024` chunks)
- Sharding is enabled by default, and is applied to arrays if their `array_shape` is larger than their `chunk_shape`. If arrays are sharded they get sharded into a single file (normally < 1GB within the `eopf-geozarr` framework)
- Compression is enabled by default: `BloscCodec(cname="zstd", clevel=3, shuffle="shuffle", blocksize=0)`

### Generic

Some other insights/definitions:
- The root/subroot `stac_discovery` of some products is faulty. By default, all groups which are `consolidated` (includes **always** the `measurement` group and other miscellaneous groups (eg. other `multiscales` in Sentinel-2)) are scanned and its arrays are added to `stac_discovery` by a per-product defined method (to keep matching asset keys). 
- Additionally, for any array which belongs to a `consolidated` group, array statistics are computed, al long as its data type allows it (eg. no `complex` for `SLC`)

### Product specific rules:

- Sentinel-1:
  1. In addition to the product root, `spatial` and `proj` are added at the product **sub-root** to denominate the burst's `bbox` in WGS84

- Sentinel-2:
  1. `multiscale` resolution steps are uniformly defined as such: `r10m` -> `r20m` -> `r60m` -> `r120m` -> `r360m` -> `r720m`
  2. the `b8a` band is injected into coarser resolutions, starting from `r20m` for `L1C`
  3. additional `multiscales` are added to the following groups:  
   - `L1C`: `conditions/mask/l1c_classification`
   - `L2A`: `conditions/mask/l1c_classification`, `conditions/mask/l2a_classification`, `quality/atmosphere`, `quality/probability`

- Sentinel-3 (https://github.com/EOPF-Explorer/data-model/issues/373 and https://github.com/EOPF-Explorer/data-model/issues/381):
  1. `multiscales` are applied to all `OLCI` products and `SLSTR LST`, but not to `SLSTR RBT` (overly complex and nested structure prohibits intuitive adaption) and `SLSTR FRP` (CPM bug prevents conversion). Multiscales are only applied in the native sensor grid and no reprojection takes place
  2. `orphan` groups are not considered in the `multiscale` application and remain untouched as a direct child of `measurements`
  3. `multiscale` resolution steps are defined for four levels (`OLCI LFR` and `OLCI EFR`) or three levels (`OLCI LRR`, `OLCI LRR`, and `SLSTR LST`): `r0` -> `r1` -> `r2` -> `r3`

## Products

Due to comment length constraints, the products are added as their own comments (grouped by sensor). The listings show the bash `tree -I '0|c|zarr.json'` command with annotation regarding consolidation and the geozarr spec.

🔵 (P) - proj
🔴 (S) - spatial
🟢 (M) - multiscale
🟣 (C) - consolidated

### S1 GRDH
<details>
<summary>S1 GRDH</summary>

```

=== S1A_IW_GRDH_1SDV_20240201T164915_20240201T164940_052368_065517_750E.zarr ===
S1A_IW_GRDH_1SDV_20240201T164915_20240201T164940_052368_065517_750E.zarr 🔵 (P), 🔴 (S)
└── S01SIWGRD_20240201T164915_0025_A299_750E_065517 🔵 (P), 🔴 (S), 🟣 (C)
    ├── conditions
    │   ├── antenna_pattern
    │   │   ├── azimuth_time
    │   │   ├── count
    │   │   ├── elevation_angle
    │   │   ├── incidence_angle
    │   │   ├── polarization
    │   │   ├── roll
    │   │   ├── slant_range_time_ap
    │   │   ├── swath
    │   │   └── terrain_height
    │   ├── attitude
    │   │   ├── azimuth_time
    │   │   ├── pitch
    │   │   ├── q0
    │   │   ├── q1
    │   │   ├── q2
    │   │   ├── q3
    │   │   ├── roll
    │   │   ├── wx
    │   │   ├── wy
    │   │   ├── wz
    │   │   └── yaw
    │   ├── coordinate_conversion
    │   │   ├── azimuth_time
    │   │   ├── gr0
    │   │   ├── grsr_coefficients
    │   │   ├── polarization
    │   │   ├── slant_range_time
    │   │   ├── sr0
    │   │   └── srgr_coefficients
    │   ├── doppler_centroid
    │   │   ├── azimuth_time
    │   │   ├── data_dc_polynomial
    │   │   ├── data_dc_rms_error
    │   │   ├── data_dc_rms_error_above_threshold
    │   │   ├── degree
    │   │   ├── fine_dce_azimuth_start_time
    │   │   ├── fine_dce_azimuth_stop_time
    │   │   ├── geometry_dc_polynomial
    │   │   ├── polarization
    │   │   └── t0
    │   ├── gcp
    │   │   ├── azimuth_time
    │   │   ├── azimuth_time_gcp
    │   │   ├── elevation_angle
    │   │   ├── ground_range
    │   │   ├── height
    │   │   ├── incidence_angle
    │   │   ├── latitude
    │   │   ├── longitude
    │   │   ├── polarization
    │   │   └── slant_range_time_gcp
    │   └── orbit
    │       ├── axis
    │       ├── azimuth_time
    │       ├── position
    │       └── velocity
    ├── measurements 🟣 (C)
    │   ├── azimuth_time
    │   ├── grd
    │   ├── ground_range
    │   └── polarization
    └── quality
        ├── calibration
        │   ├── azimuth_time
        │   ├── beta_nought
        │   ├── dn
        │   ├── gamma
        │   ├── ground_range
        │   ├── polarization
        │   └── sigma_nought
        ├── noise_azimuth
        │   ├── azimuth_time
        │   ├── first_azimuth_line
        │   ├── first_range_sample
        │   ├── last_azimuth_line
        │   ├── last_range_sample
        │   ├── noise_azimuth_lut
        │   ├── polarization
        │   └── swath
        └── noise_range
            ├── azimuth_time
            ├── ground_range
            ├── noise_range_lut
            └── polarization
```
</details>

### S1 GRDM
<details>
<summary>S1 GRDM</summary>

```

=== S1B_EW_GRDM_1SDV_20210528T082042_20210528T082142_027102_033CCF_D55D.zarr ===
S1B_EW_GRDM_1SDV_20210528T082042_20210528T082142_027102_033CCF_D55D.zarr 🔵 (P), 🔴 (S)
└── S01SEWGRD_20210528T082042_0060_B155_D55D_033CCF 🔵 (P), 🔴 (S), 🟣 (C)
    ├── conditions
    │   ├── antenna_pattern
    │   │   ├── azimuth_time
    │   │   ├── count
    │   │   ├── elevation_angle
    │   │   ├── incidence_angle
    │   │   ├── polarization
    │   │   ├── roll
    │   │   ├── slant_range_time_ap
    │   │   ├── swath
    │   │   └── terrain_height
    │   ├── attitude
    │   │   ├── azimuth_time
    │   │   ├── pitch
    │   │   ├── q0
    │   │   ├── q1
    │   │   ├── q2
    │   │   ├── q3
    │   │   ├── roll
    │   │   ├── wx
    │   │   ├── wy
    │   │   ├── wz
    │   │   └── yaw
    │   ├── coordinate_conversion
    │   │   ├── azimuth_time
    │   │   ├── gr0
    │   │   ├── grsr_coefficients
    │   │   ├── polarization
    │   │   ├── slant_range_time
    │   │   ├── sr0
    │   │   └── srgr_coefficients
    │   ├── doppler_centroid
    │   │   ├── azimuth_time
    │   │   ├── data_dc_polynomial
    │   │   ├── data_dc_rms_error
    │   │   ├── data_dc_rms_error_above_threshold
    │   │   ├── degree
    │   │   ├── fine_dce_azimuth_start_time
    │   │   ├── fine_dce_azimuth_stop_time
    │   │   ├── geometry_dc_polynomial
    │   │   ├── polarization
    │   │   └── t0
    │   ├── gcp
    │   │   ├── azimuth_time
    │   │   ├── azimuth_time_gcp
    │   │   ├── elevation_angle
    │   │   ├── ground_range
    │   │   ├── height
    │   │   ├── incidence_angle
    │   │   ├── latitude
    │   │   ├── longitude
    │   │   ├── polarization
    │   │   └── slant_range_time_gcp
    │   └── orbit
    │       ├── axis
    │       ├── azimuth_time
    │       ├── position
    │       └── velocity
    ├── measurements 🟣 (C)
    │   ├── azimuth_time
    │   ├── grd
    │   ├── ground_range
    │   └── polarization
    └── quality
        ├── calibration
        │   ├── azimuth_time
        │   ├── beta_nought
        │   ├── dn
        │   ├── gamma
        │   ├── ground_range
        │   ├── polarization
        │   └── sigma_nought
        ├── noise_azimuth
        │   ├── azimuth_time
        │   ├── first_azimuth_line
        │   ├── first_range_sample
        │   ├── last_azimuth_line
        │   ├── last_range_sample
        │   ├── noise_azimuth_lut
        │   ├── polarization
        │   └── swath
        └── noise_range
            ├── azimuth_time
            ├── ground_range
            ├── noise_range_lut
            └── polarization
```
</details>


### S1 SLC
<details>
<summary>S1 SLC</summary>

```

=== S1C_IW_SLC__1SDV_20260731T234807_20260731T234821_008794_0116E8_C079.zarr ===
S1C_IW_SLC__1SDV_20260731T234807_20260731T234821_008794_0116E8_C079.zarr 🔵 (P), 🔴 (S)
├── S01SIWSLC_20260731T234807_0014_C050_C079_0116E8_IW1_258173 🔵 (P), 🔴 (S), 🟣 (C)
│   ├── conditions
│   │   ├── antenna_pattern
│   │   │   ├── azimuth_time
│   │   │   ├── count
│   │   │   ├── elevation_angle
│   │   │   ├── incidence_angle
│   │   │   ├── polarization
│   │   │   ├── roll
│   │   │   ├── slant_range_time_ap
│   │   │   ├── swath
│   │   │   └── terrain_height
│   │   ├── attitude
│   │   │   ├── azimuth_time
│   │   │   ├── pitch
│   │   │   ├── q0
│   │   │   ├── q1
│   │   │   ├── q2
│   │   │   ├── q3
│   │   │   ├── roll
│   │   │   ├── wx
│   │   │   ├── wy
│   │   │   ├── wz
│   │   │   └── yaw
│   │   ├── doppler_centroid
│   │   │   ├── azimuth_time
│   │   │   ├── data_dc_polynomial
│   │   │   ├── data_dc_rms_error
│   │   │   ├── data_dc_rms_error_above_threshold
│   │   │   ├── degree
│   │   │   ├── fine_dce_azimuth_start_time
│   │   │   ├── fine_dce_azimuth_stop_time
│   │   │   ├── geometry_dc_polynomial
│   │   │   ├── polarization
│   │   │   └── t0
│   │   ├── gcp
│   │   │   ├── azimuth_time
│   │   │   ├── azimuth_time_gcp
│   │   │   ├── elevation_angle
│   │   │   ├── height
│   │   │   ├── incidence_angle
│   │   │   ├── latitude
│   │   │   ├── longitude
│   │   │   ├── polarization
│   │   │   ├── slant_range_time
│   │   │   └── slant_range_time_gcp
│   │   └── orbit
│   │       ├── axis
│   │       ├── azimuth_time
│   │       ├── position
│   │       └── velocity
│   ├── measurements 🟣 (C)
│   │   ├── azimuth_time
│   │   ├── polarization
│   │   ├── slant_range_time
│   │   └── slc
│   └── quality
│       ├── calibration
│       │   ├── azimuth_time
│       │   ├── beta_nought
│       │   ├── dn
│       │   ├── gamma
│       │   ├── polarization
│       │   ├── sigma_nought
│       │   └── slant_range_time
│       ├── noise_azimuth
│       │   ├── azimuth_time
│       │   ├── first_azimuth_line
│       │   ├── first_range_sample
│       │   ├── last_azimuth_line
│       │   ├── last_range_sample
│       │   ├── noise_azimuth_lut
│       │   ├── polarization
│       │   └── swath
│       └── noise_range
│           ├── azimuth_time
│           ├── noise_range_lut
│           ├── polarization
│           └── slant_range_time
├── S01SIWSLC_20260731T234807_0014_C050_C079_0116E8_IW1_258174 🔵 (P), 🔴 (S), 🟣 (C)
│   ├── conditions
│   │   ├── antenna_pattern
│   │   │   ├── azimuth_time
│   │   │   ├── count
│   │   │   ├── elevation_angle
│   │   │   ├── incidence_angle
│   │   │   ├── polarization
│   │   │   ├── roll
│   │   │   ├── slant_range_time_ap
│   │   │   ├── swath
│   │   │   └── terrain_height
│   │   ├── attitude
│   │   │   ├── azimuth_time
│   │   │   ├── pitch
│   │   │   ├── q0
│   │   │   ├── q1
│   │   │   ├── q2
│   │   │   ├── q3
│   │   │   ├── roll
│   │   │   ├── wx
│   │   │   ├── wy
│   │   │   ├── wz
│   │   │   └── yaw
│   │   ├── doppler_centroid
│   │   │   ├── azimuth_time
│   │   │   ├── data_dc_polynomial
│   │   │   ├── data_dc_rms_error
│   │   │   ├── data_dc_rms_error_above_threshold
│   │   │   ├── degree
│   │   │   ├── fine_dce_azimuth_start_time
│   │   │   ├── fine_dce_azimuth_stop_time
│   │   │   ├── geometry_dc_polynomial
│   │   │   ├── polarization
│   │   │   └── t0
│   │   ├── gcp
│   │   │   ├── azimuth_time
│   │   │   ├── azimuth_time_gcp
│   │   │   ├── elevation_angle
│   │   │   ├── height
│   │   │   ├── incidence_angle
│   │   │   ├── latitude
│   │   │   ├── longitude
│   │   │   ├── polarization
│   │   │   ├── slant_range_time
│   │   │   └── slant_range_time_gcp
│   │   └── orbit
│   │       ├── axis
│   │       ├── azimuth_time
│   │       ├── position
│   │       └── velocity
│   ├── measurements 🟣 (C)
│   │   ├── azimuth_time
│   │   ├── polarization
│   │   ├── slant_range_time
│   │   └── slc
│   └── quality
│       ├── calibration
│       │   ├── azimuth_time
│       │   ├── beta_nought
│       │   ├── dn
│       │   ├── gamma
│       │   ├── polarization
│       │   ├── sigma_nought
│       │   └── slant_range_time
│       ├── noise_azimuth
│       │   ├── azimuth_time
│       │   ├── first_azimuth_line
│       │   ├── first_range_sample
│       │   ├── last_azimuth_line
│       │   ├── last_range_sample
│       │   ├── noise_azimuth_lut
│       │   ├── polarization
│       │   └── swath
│       └── noise_range
│           ├── azimuth_time
│           ├── noise_range_lut
│           ├── polarization
│           └── slant_range_time
├── S01SIWSLC_20260731T234807_0014_C050_C079_0116E8_IW1_258175 🔵 (P), 🔴 (S), 🟣 (C)
│   ├── conditions
│   │   ├── antenna_pattern
│   │   │   ├── azimuth_time
│   │   │   ├── count
│   │   │   ├── elevation_angle
│   │   │   ├── incidence_angle
│   │   │   ├── polarization
│   │   │   ├── roll
│   │   │   ├── slant_range_time_ap
│   │   │   ├── swath
│   │   │   └── terrain_height
│   │   ├── attitude
│   │   │   ├── azimuth_time
│   │   │   ├── pitch
│   │   │   ├── q0
│   │   │   ├── q1
│   │   │   ├── q2
│   │   │   ├── q3
│   │   │   ├── roll
│   │   │   ├── wx
│   │   │   ├── wy
│   │   │   ├── wz
│   │   │   └── yaw
│   │   ├── doppler_centroid
│   │   │   ├── azimuth_time
│   │   │   ├── data_dc_polynomial
│   │   │   ├── data_dc_rms_error
│   │   │   ├── data_dc_rms_error_above_threshold
│   │   │   ├── degree
│   │   │   ├── fine_dce_azimuth_start_time
│   │   │   ├── fine_dce_azimuth_stop_time
│   │   │   ├── geometry_dc_polynomial
│   │   │   ├── polarization
│   │   │   └── t0
│   │   ├── gcp
│   │   │   ├── azimuth_time
│   │   │   ├── azimuth_time_gcp
│   │   │   ├── elevation_angle
│   │   │   ├── height
│   │   │   ├── incidence_angle
│   │   │   ├── latitude
│   │   │   ├── longitude
│   │   │   ├── polarization
│   │   │   ├── slant_range_time
│   │   │   └── slant_range_time_gcp
│   │   └── orbit
│   │       ├── axis
│   │       ├── azimuth_time
│   │       ├── position
│   │       └── velocity
│   ├── measurements 🟣 (C)
│   │   ├── azimuth_time
│   │   ├── polarization
│   │   ├── slant_range_time
│   │   └── slc
│   └── quality
│       ├── calibration
│       │   ├── azimuth_time
│       │   ├── beta_nought
│       │   ├── dn
│       │   ├── gamma
│       │   ├── polarization
│       │   ├── sigma_nought
│       │   └── slant_range_time
│       ├── noise_azimuth
│       │   ├── azimuth_time
│       │   ├── first_azimuth_line
│       │   ├── first_range_sample
│       │   ├── last_azimuth_line
│       │   ├── last_range_sample
│       │   ├── noise_azimuth_lut
│       │   ├── polarization
│       │   └── swath
│       └── noise_range
│           ├── azimuth_time
│           ├── noise_range_lut
│           ├── polarization
│           └── slant_range_time
├── S01SIWSLC_20260731T234807_0014_C050_C079_0116E8_IW1_258176 🔵 (P), 🔴 (S), 🟣 (C)
│   ├── conditions
│   │   ├── antenna_pattern
│   │   │   ├── azimuth_time
│   │   │   ├── count
│   │   │   ├── elevation_angle
│   │   │   ├── incidence_angle
│   │   │   ├── polarization
│   │   │   ├── roll
│   │   │   ├── slant_range_time_ap
│   │   │   ├── swath
│   │   │   └── terrain_height
│   │   ├── attitude
│   │   │   ├── azimuth_time
│   │   │   ├── pitch
│   │   │   ├── q0
│   │   │   ├── q1
│   │   │   ├── q2
│   │   │   ├── q3
│   │   │   ├── roll
│   │   │   ├── wx
│   │   │   ├── wy
│   │   │   ├── wz
│   │   │   └── yaw
│   │   ├── doppler_centroid
│   │   │   ├── azimuth_time
│   │   │   ├── data_dc_polynomial
│   │   │   ├── data_dc_rms_error
│   │   │   ├── data_dc_rms_error_above_threshold
│   │   │   ├── degree
│   │   │   ├── fine_dce_azimuth_start_time
│   │   │   ├── fine_dce_azimuth_stop_time
│   │   │   ├── geometry_dc_polynomial
│   │   │   ├── polarization
│   │   │   └── t0
│   │   ├── gcp
│   │   │   ├── azimuth_time
│   │   │   ├── azimuth_time_gcp
│   │   │   ├── elevation_angle
│   │   │   ├── height
│   │   │   ├── incidence_angle
│   │   │   ├── latitude
│   │   │   ├── longitude
│   │   │   ├── polarization
│   │   │   ├── slant_range_time
│   │   │   └── slant_range_time_gcp
│   │   └── orbit
│   │       ├── axis
│   │       ├── azimuth_time
│   │       ├── position
│   │       └── velocity
│   ├── measurements 🟣 (C)
│   │   ├── azimuth_time
│   │   ├── polarization
│   │   ├── slant_range_time
│   │   └── slc
│   └── quality
│       ├── calibration
│       │   ├── azimuth_time
│       │   ├── beta_nought
│       │   ├── dn
│       │   ├── gamma
│       │   ├── polarization
│       │   ├── sigma_nought
│       │   └── slant_range_time
│       ├── noise_azimuth
│       │   ├── azimuth_time
│       │   ├── first_azimuth_line
│       │   ├── first_range_sample
│       │   ├── last_azimuth_line
│       │   ├── last_range_sample
│       │   ├── noise_azimuth_lut
│       │   ├── polarization
│       │   └── swath
│       └── noise_range
│           ├── azimuth_time
│           ├── noise_range_lut
│           ├── polarization
│           └── slant_range_time
├── S01SIWSLC_20260731T234807_0014_C050_C079_0116E8_IW2_258173 🔵 (P), 🔴 (S), 🟣 (C)
│   ├── conditions
│   │   ├── antenna_pattern
│   │   │   ├── azimuth_time
│   │   │   ├── count
│   │   │   ├── elevation_angle
│   │   │   ├── incidence_angle
│   │   │   ├── polarization
│   │   │   ├── roll
│   │   │   ├── slant_range_time_ap
│   │   │   ├── swath
│   │   │   └── terrain_height
│   │   ├── attitude
│   │   │   ├── azimuth_time
│   │   │   ├── pitch
│   │   │   ├── q0
│   │   │   ├── q1
│   │   │   ├── q2
│   │   │   ├── q3
│   │   │   ├── roll
│   │   │   ├── wx
│   │   │   ├── wy
│   │   │   ├── wz
│   │   │   └── yaw
│   │   ├── doppler_centroid
│   │   │   ├── azimuth_time
│   │   │   ├── data_dc_polynomial
│   │   │   ├── data_dc_rms_error
│   │   │   ├── data_dc_rms_error_above_threshold
│   │   │   ├── degree
│   │   │   ├── fine_dce_azimuth_start_time
│   │   │   ├── fine_dce_azimuth_stop_time
│   │   │   ├── geometry_dc_polynomial
│   │   │   ├── polarization
│   │   │   └── t0
│   │   ├── gcp
│   │   │   ├── azimuth_time
│   │   │   ├── azimuth_time_gcp
│   │   │   ├── elevation_angle
│   │   │   ├── height
│   │   │   ├── incidence_angle
│   │   │   ├── latitude
│   │   │   ├── longitude
│   │   │   ├── polarization
│   │   │   ├── slant_range_time
│   │   │   └── slant_range_time_gcp
│   │   └── orbit
│   │       ├── axis
│   │       ├── azimuth_time
│   │       ├── position
│   │       └── velocity
│   ├── measurements 🟣 (C)
│   │   ├── azimuth_time
│   │   ├── polarization
│   │   ├── slant_range_time
│   │   └── slc
│   └── quality
│       ├── calibration
│       │   ├── azimuth_time
│       │   ├── beta_nought
│       │   ├── dn
│       │   ├── gamma
│       │   ├── polarization
│       │   ├── sigma_nought
│       │   └── slant_range_time
│       ├── noise_azimuth
│       │   ├── azimuth_time
│       │   ├── first_azimuth_line
│       │   ├── first_range_sample
│       │   ├── last_azimuth_line
│       │   ├── last_range_sample
│       │   ├── noise_azimuth_lut
│       │   ├── polarization
│       │   └── swath
│       └── noise_range
│           ├── azimuth_time
│           ├── noise_range_lut
│           ├── polarization
│           └── slant_range_time
├── S01SIWSLC_20260731T234807_0014_C050_C079_0116E8_IW2_258174 🔵 (P), 🔴 (S), 🟣 (C)
│   ├── conditions
│   │   ├── antenna_pattern
│   │   │   ├── azimuth_time
│   │   │   ├── count
│   │   │   ├── elevation_angle
│   │   │   ├── incidence_angle
│   │   │   ├── polarization
│   │   │   ├── roll
│   │   │   ├── slant_range_time_ap
│   │   │   ├── swath
│   │   │   └── terrain_height
│   │   ├── attitude
│   │   │   ├── azimuth_time
│   │   │   ├── pitch
│   │   │   ├── q0
│   │   │   ├── q1
│   │   │   ├── q2
│   │   │   ├── q3
│   │   │   ├── roll
│   │   │   ├── wx
│   │   │   ├── wy
│   │   │   ├── wz
│   │   │   └── yaw
│   │   ├── doppler_centroid
│   │   │   ├── azimuth_time
│   │   │   ├── data_dc_polynomial
│   │   │   ├── data_dc_rms_error
│   │   │   ├── data_dc_rms_error_above_threshold
│   │   │   ├── degree
│   │   │   ├── fine_dce_azimuth_start_time
│   │   │   ├── fine_dce_azimuth_stop_time
│   │   │   ├── geometry_dc_polynomial
│   │   │   ├── polarization
│   │   │   └── t0
│   │   ├── gcp
│   │   │   ├── azimuth_time
│   │   │   ├── azimuth_time_gcp
│   │   │   ├── elevation_angle
│   │   │   ├── height
│   │   │   ├── incidence_angle
│   │   │   ├── latitude
│   │   │   ├── longitude
│   │   │   ├── polarization
│   │   │   ├── slant_range_time
│   │   │   └── slant_range_time_gcp
│   │   └── orbit
│   │       ├── axis
│   │       ├── azimuth_time
│   │       ├── position
│   │       └── velocity
│   ├── measurements 🟣 (C)
│   │   ├── azimuth_time
│   │   ├── polarization
│   │   ├── slant_range_time
│   │   └── slc
│   └── quality
│       ├── calibration
│       │   ├── azimuth_time
│       │   ├── beta_nought
│       │   ├── dn
│       │   ├── gamma
│       │   ├── polarization
│       │   ├── sigma_nought
│       │   └── slant_range_time
│       ├── noise_azimuth
│       │   ├── azimuth_time
│       │   ├── first_azimuth_line
│       │   ├── first_range_sample
│       │   ├── last_azimuth_line
│       │   ├── last_range_sample
│       │   ├── noise_azimuth_lut
│       │   ├── polarization
│       │   └── swath
│       └── noise_range
│           ├── azimuth_time
│           ├── noise_range_lut
│           ├── polarization
│           └── slant_range_time
├── S01SIWSLC_20260731T234807_0014_C050_C079_0116E8_IW2_258175 🔵 (P), 🔴 (S), 🟣 (C)
│   ├── conditions
│   │   ├── antenna_pattern
│   │   │   ├── azimuth_time
│   │   │   ├── count
│   │   │   ├── elevation_angle
│   │   │   ├── incidence_angle
│   │   │   ├── polarization
│   │   │   ├── roll
│   │   │   ├── slant_range_time_ap
│   │   │   ├── swath
│   │   │   └── terrain_height
│   │   ├── attitude
│   │   │   ├── azimuth_time
│   │   │   ├── pitch
│   │   │   ├── q0
│   │   │   ├── q1
│   │   │   ├── q2
│   │   │   ├── q3
│   │   │   ├── roll
│   │   │   ├── wx
│   │   │   ├── wy
│   │   │   ├── wz
│   │   │   └── yaw
│   │   ├── doppler_centroid
│   │   │   ├── azimuth_time
│   │   │   ├── data_dc_polynomial
│   │   │   ├── data_dc_rms_error
│   │   │   ├── data_dc_rms_error_above_threshold
│   │   │   ├── degree
│   │   │   ├── fine_dce_azimuth_start_time
│   │   │   ├── fine_dce_azimuth_stop_time
│   │   │   ├── geometry_dc_polynomial
│   │   │   ├── polarization
│   │   │   └── t0
│   │   ├── gcp
│   │   │   ├── azimuth_time
│   │   │   ├── azimuth_time_gcp
│   │   │   ├── elevation_angle
│   │   │   ├── height
│   │   │   ├── incidence_angle
│   │   │   ├── latitude
│   │   │   ├── longitude
│   │   │   ├── polarization
│   │   │   ├── slant_range_time
│   │   │   └── slant_range_time_gcp
│   │   └── orbit
│   │       ├── axis
│   │       ├── azimuth_time
│   │       ├── position
│   │       └── velocity
│   ├── measurements 🟣 (C)
│   │   ├── azimuth_time
│   │   ├── polarization
│   │   ├── slant_range_time
│   │   └── slc
│   └── quality
│       ├── calibration
│       │   ├── azimuth_time
│       │   ├── beta_nought
│       │   ├── dn
│       │   ├── gamma
│       │   ├── polarization
│       │   ├── sigma_nought
│       │   └── slant_range_time
│       ├── noise_azimuth
│       │   ├── azimuth_time
│       │   ├── first_azimuth_line
│       │   ├── first_range_sample
│       │   ├── last_azimuth_line
│       │   ├── last_range_sample
│       │   ├── noise_azimuth_lut
│       │   ├── polarization
│       │   └── swath
│       └── noise_range
│           ├── azimuth_time
│           ├── noise_range_lut
│           ├── polarization
│           └── slant_range_time
├── S01SIWSLC_20260731T234807_0014_C050_C079_0116E8_IW2_258176 🔵 (P), 🔴 (S), 🟣 (C)
│   ├── conditions
│   │   ├── antenna_pattern
│   │   │   ├── azimuth_time
│   │   │   ├── count
│   │   │   ├── elevation_angle
│   │   │   ├── incidence_angle
│   │   │   ├── polarization
│   │   │   ├── roll
│   │   │   ├── slant_range_time_ap
│   │   │   ├── swath
│   │   │   └── terrain_height
│   │   ├── attitude
│   │   │   ├── azimuth_time
│   │   │   ├── pitch
│   │   │   ├── q0
│   │   │   ├── q1
│   │   │   ├── q2
│   │   │   ├── q3
│   │   │   ├── roll
│   │   │   ├── wx
│   │   │   ├── wy
│   │   │   ├── wz
│   │   │   └── yaw
│   │   ├── doppler_centroid
│   │   │   ├── azimuth_time
│   │   │   ├── data_dc_polynomial
│   │   │   ├── data_dc_rms_error
│   │   │   ├── data_dc_rms_error_above_threshold
│   │   │   ├── degree
│   │   │   ├── fine_dce_azimuth_start_time
│   │   │   ├── fine_dce_azimuth_stop_time
│   │   │   ├── geometry_dc_polynomial
│   │   │   ├── polarization
│   │   │   └── t0
│   │   ├── gcp
│   │   │   ├── azimuth_time
│   │   │   ├── azimuth_time_gcp
│   │   │   ├── elevation_angle
│   │   │   ├── height
│   │   │   ├── incidence_angle
│   │   │   ├── latitude
│   │   │   ├── longitude
│   │   │   ├── polarization
│   │   │   ├── slant_range_time
│   │   │   └── slant_range_time_gcp
│   │   └── orbit
│   │       ├── axis
│   │       ├── azimuth_time
│   │       ├── position
│   │       └── velocity
│   ├── measurements 🟣 (C)
│   │   ├── azimuth_time
│   │   ├── polarization
│   │   ├── slant_range_time
│   │   └── slc
│   └── quality
│       ├── calibration
│       │   ├── azimuth_time
│       │   ├── beta_nought
│       │   ├── dn
│       │   ├── gamma
│       │   ├── polarization
│       │   ├── sigma_nought
│       │   └── slant_range_time
│       ├── noise_azimuth
│       │   ├── azimuth_time
│       │   ├── first_azimuth_line
│       │   ├── first_range_sample
│       │   ├── last_azimuth_line
│       │   ├── last_range_sample
│       │   ├── noise_azimuth_lut
│       │   ├── polarization
│       │   └── swath
│       └── noise_range
│           ├── azimuth_time
│           ├── noise_range_lut
│           ├── polarization
│           └── slant_range_time
├── S01SIWSLC_20260731T234807_0014_C050_C079_0116E8_IW3_258172 🔵 (P), 🔴 (S), 🟣 (C)
│   ├── conditions
│   │   ├── antenna_pattern
│   │   │   ├── azimuth_time
│   │   │   ├── count
│   │   │   ├── elevation_angle
│   │   │   ├── incidence_angle
│   │   │   ├── polarization
│   │   │   ├── roll
│   │   │   ├── slant_range_time_ap
│   │   │   ├── swath
│   │   │   └── terrain_height
│   │   ├── attitude
│   │   │   ├── azimuth_time
│   │   │   ├── pitch
│   │   │   ├── q0
│   │   │   ├── q1
│   │   │   ├── q2
│   │   │   ├── q3
│   │   │   ├── roll
│   │   │   ├── wx
│   │   │   ├── wy
│   │   │   ├── wz
│   │   │   └── yaw
│   │   ├── doppler_centroid
│   │   │   ├── azimuth_time
│   │   │   ├── data_dc_polynomial
│   │   │   ├── data_dc_rms_error
│   │   │   ├── data_dc_rms_error_above_threshold
│   │   │   ├── degree
│   │   │   ├── fine_dce_azimuth_start_time
│   │   │   ├── fine_dce_azimuth_stop_time
│   │   │   ├── geometry_dc_polynomial
│   │   │   ├── polarization
│   │   │   └── t0
│   │   ├── gcp
│   │   │   ├── azimuth_time
│   │   │   ├── azimuth_time_gcp
│   │   │   ├── elevation_angle
│   │   │   ├── height
│   │   │   ├── incidence_angle
│   │   │   ├── latitude
│   │   │   ├── longitude
│   │   │   ├── polarization
│   │   │   ├── slant_range_time
│   │   │   └── slant_range_time_gcp
│   │   └── orbit
│   │       ├── axis
│   │       ├── azimuth_time
│   │       ├── position
│   │       └── velocity
│   ├── measurements 🟣 (C)
│   │   ├── azimuth_time
│   │   ├── polarization
│   │   ├── slant_range_time
│   │   └── slc
│   └── quality
│       ├── calibration
│       │   ├── azimuth_time
│       │   ├── beta_nought
│       │   ├── dn
│       │   ├── gamma
│       │   ├── polarization
│       │   ├── sigma_nought
│       │   └── slant_range_time
│       ├── noise_azimuth
│       │   ├── azimuth_time
│       │   ├── first_azimuth_line
│       │   ├── first_range_sample
│       │   ├── last_azimuth_line
│       │   ├── last_range_sample
│       │   ├── noise_azimuth_lut
│       │   ├── polarization
│       │   └── swath
│       └── noise_range
│           ├── azimuth_time
│           ├── noise_range_lut
│           ├── polarization
│           └── slant_range_time
├── S01SIWSLC_20260731T234807_0014_C050_C079_0116E8_IW3_258173 🔵 (P), 🔴 (S), 🟣 (C)
│   ├── conditions
│   │   ├── antenna_pattern
│   │   │   ├── azimuth_time
│   │   │   ├── count
│   │   │   ├── elevation_angle
│   │   │   ├── incidence_angle
│   │   │   ├── polarization
│   │   │   ├── roll
│   │   │   ├── slant_range_time_ap
│   │   │   ├── swath
│   │   │   └── terrain_height
│   │   ├── attitude
│   │   │   ├── azimuth_time
│   │   │   ├── pitch
│   │   │   ├── q0
│   │   │   ├── q1
│   │   │   ├── q2
│   │   │   ├── q3
│   │   │   ├── roll
│   │   │   ├── wx
│   │   │   ├── wy
│   │   │   ├── wz
│   │   │   └── yaw
│   │   ├── doppler_centroid
│   │   │   ├── azimuth_time
│   │   │   ├── data_dc_polynomial
│   │   │   ├── data_dc_rms_error
│   │   │   ├── data_dc_rms_error_above_threshold
│   │   │   ├── degree
│   │   │   ├── fine_dce_azimuth_start_time
│   │   │   ├── fine_dce_azimuth_stop_time
│   │   │   ├── geometry_dc_polynomial
│   │   │   ├── polarization
│   │   │   └── t0
│   │   ├── gcp
│   │   │   ├── azimuth_time
│   │   │   ├── azimuth_time_gcp
│   │   │   ├── elevation_angle
│   │   │   ├── height
│   │   │   ├── incidence_angle
│   │   │   ├── latitude
│   │   │   ├── longitude
│   │   │   ├── polarization
│   │   │   ├── slant_range_time
│   │   │   └── slant_range_time_gcp
│   │   └── orbit
│   │       ├── axis
│   │       ├── azimuth_time
│   │       ├── position
│   │       └── velocity
│   ├── measurements 🟣 (C)
│   │   ├── azimuth_time
│   │   ├── polarization
│   │   ├── slant_range_time
│   │   └── slc
│   └── quality
│       ├── calibration
│       │   ├── azimuth_time
│       │   ├── beta_nought
│       │   ├── dn
│       │   ├── gamma
│       │   ├── polarization
│       │   ├── sigma_nought
│       │   └── slant_range_time
│       ├── noise_azimuth
│       │   ├── azimuth_time
│       │   ├── first_azimuth_line
│       │   ├── first_range_sample
│       │   ├── last_azimuth_line
│       │   ├── last_range_sample
│       │   ├── noise_azimuth_lut
│       │   ├── polarization
│       │   └── swath
│       └── noise_range
│           ├── azimuth_time
│           ├── noise_range_lut
│           ├── polarization
│           └── slant_range_time
├── S01SIWSLC_20260731T234807_0014_C050_C079_0116E8_IW3_258174 🔵 (P), 🔴 (S), 🟣 (C)
│   ├── conditions
│   │   ├── antenna_pattern
│   │   │   ├── azimuth_time
│   │   │   ├── count
│   │   │   ├── elevation_angle
│   │   │   ├── incidence_angle
│   │   │   ├── polarization
│   │   │   ├── roll
│   │   │   ├── slant_range_time_ap
│   │   │   ├── swath
│   │   │   └── terrain_height
│   │   ├── attitude
│   │   │   ├── azimuth_time
│   │   │   ├── pitch
│   │   │   ├── q0
│   │   │   ├── q1
│   │   │   ├── q2
│   │   │   ├── q3
│   │   │   ├── roll
│   │   │   ├── wx
│   │   │   ├── wy
│   │   │   ├── wz
│   │   │   └── yaw
│   │   ├── doppler_centroid
│   │   │   ├── azimuth_time
│   │   │   ├── data_dc_polynomial
│   │   │   ├── data_dc_rms_error
│   │   │   ├── data_dc_rms_error_above_threshold
│   │   │   ├── degree
│   │   │   ├── fine_dce_azimuth_start_time
│   │   │   ├── fine_dce_azimuth_stop_time
│   │   │   ├── geometry_dc_polynomial
│   │   │   ├── polarization
│   │   │   └── t0
│   │   ├── gcp
│   │   │   ├── azimuth_time
│   │   │   ├── azimuth_time_gcp
│   │   │   ├── elevation_angle
│   │   │   ├── height
│   │   │   ├── incidence_angle
│   │   │   ├── latitude
│   │   │   ├── longitude
│   │   │   ├── polarization
│   │   │   ├── slant_range_time
│   │   │   └── slant_range_time_gcp
│   │   └── orbit
│   │       ├── axis
│   │       ├── azimuth_time
│   │       ├── position
│   │       └── velocity
│   ├── measurements 🟣 (C)
│   │   ├── azimuth_time
│   │   ├── polarization
│   │   ├── slant_range_time
│   │   └── slc
│   └── quality
│       ├── calibration
│       │   ├── azimuth_time
│       │   ├── beta_nought
│       │   ├── dn
│       │   ├── gamma
│       │   ├── polarization
│       │   ├── sigma_nought
│       │   └── slant_range_time
│       ├── noise_azimuth
│       │   ├── azimuth_time
│       │   ├── first_azimuth_line
│       │   ├── first_range_sample
│       │   ├── last_azimuth_line
│       │   ├── last_range_sample
│       │   ├── noise_azimuth_lut
│       │   ├── polarization
│       │   └── swath
│       └── noise_range
│           ├── azimuth_time
│           ├── noise_range_lut
│           ├── polarization
│           └── slant_range_time
├── S01SIWSLC_20260731T234807_0014_C050_C079_0116E8_IW3_258175 🔵 (P), 🔴 (S), 🟣 (C)
│   ├── conditions
│   │   ├── antenna_pattern
│   │   │   ├── azimuth_time
│   │   │   ├── count
│   │   │   ├── elevation_angle
│   │   │   ├── incidence_angle
│   │   │   ├── polarization
│   │   │   ├── roll
│   │   │   ├── slant_range_time_ap
│   │   │   ├── swath
│   │   │   └── terrain_height
│   │   ├── attitude
│   │   │   ├── azimuth_time
│   │   │   ├── pitch
│   │   │   ├── q0
│   │   │   ├── q1
│   │   │   ├── q2
│   │   │   ├── q3
│   │   │   ├── roll
│   │   │   ├── wx
│   │   │   ├── wy
│   │   │   ├── wz
│   │   │   └── yaw
│   │   ├── doppler_centroid
│   │   │   ├── azimuth_time
│   │   │   ├── data_dc_polynomial
│   │   │   ├── data_dc_rms_error
│   │   │   ├── data_dc_rms_error_above_threshold
│   │   │   ├── degree
│   │   │   ├── fine_dce_azimuth_start_time
│   │   │   ├── fine_dce_azimuth_stop_time
│   │   │   ├── geometry_dc_polynomial
│   │   │   ├── polarization
│   │   │   └── t0
│   │   ├── gcp
│   │   │   ├── azimuth_time
│   │   │   ├── azimuth_time_gcp
│   │   │   ├── elevation_angle
│   │   │   ├── height
│   │   │   ├── incidence_angle
│   │   │   ├── latitude
│   │   │   ├── longitude
│   │   │   ├── polarization
│   │   │   ├── slant_range_time
│   │   │   └── slant_range_time_gcp
│   │   └── orbit
│   │       ├── axis
│   │       ├── azimuth_time
│   │       ├── position
│   │       └── velocity
│   ├── measurements 🟣 (C)
│   │   ├── azimuth_time
│   │   ├── polarization
│   │   ├── slant_range_time
│   │   └── slc
│   └── quality
│       ├── calibration
│       │   ├── azimuth_time
│       │   ├── beta_nought
│       │   ├── dn
│       │   ├── gamma
│       │   ├── polarization
│       │   ├── sigma_nought
│       │   └── slant_range_time
│       ├── noise_azimuth
│       │   ├── azimuth_time
│       │   ├── first_azimuth_line
│       │   ├── first_range_sample
│       │   ├── last_azimuth_line
│       │   ├── last_range_sample
│       │   ├── noise_azimuth_lut
│       │   ├── polarization
│       │   └── swath
│       └── noise_range
│           ├── azimuth_time
│           ├── noise_range_lut
│           ├── polarization
│           └── slant_range_time
└── S01SIWSLC_20260731T234807_0014_C050_C079_0116E8_IW3_258176 🔵 (P), 🔴 (S), 🟣 (C)
    ├── conditions
    │   ├── antenna_pattern
    │   │   ├── azimuth_time
    │   │   ├── count
    │   │   ├── elevation_angle
    │   │   ├── incidence_angle
    │   │   ├── polarization
    │   │   ├── roll
    │   │   ├── slant_range_time_ap
    │   │   ├── swath
    │   │   └── terrain_height
    │   ├── attitude
    │   │   ├── azimuth_time
    │   │   ├── pitch
    │   │   ├── q0
    │   │   ├── q1
    │   │   ├── q2
    │   │   ├── q3
    │   │   ├── roll
    │   │   ├── wx
    │   │   ├── wy
    │   │   ├── wz
    │   │   └── yaw
    │   ├── doppler_centroid
    │   │   ├── azimuth_time
    │   │   ├── data_dc_polynomial
    │   │   ├── data_dc_rms_error
    │   │   ├── data_dc_rms_error_above_threshold
    │   │   ├── degree
    │   │   ├── fine_dce_azimuth_start_time
    │   │   ├── fine_dce_azimuth_stop_time
    │   │   ├── geometry_dc_polynomial
    │   │   ├── polarization
    │   │   └── t0
    │   ├── gcp
    │   │   ├── azimuth_time
    │   │   ├── azimuth_time_gcp
    │   │   ├── elevation_angle
    │   │   ├── height
    │   │   ├── incidence_angle
    │   │   ├── latitude
    │   │   ├── longitude
    │   │   ├── polarization
    │   │   ├── slant_range_time
    │   │   └── slant_range_time_gcp
    │   └── orbit
    │       ├── axis
    │       ├── azimuth_time
    │       ├── position
    │       └── velocity
    ├── measurements 🟣 (C)
    │   ├── azimuth_time
    │   ├── polarization
    │   ├── slant_range_time
    │   └── slc
    └── quality
        ├── calibration
        │   ├── azimuth_time
        │   ├── beta_nought
        │   ├── dn
        │   ├── gamma
        │   ├── polarization
        │   ├── sigma_nought
        │   └── slant_range_time
        ├── noise_azimuth
        │   ├── azimuth_time
        │   ├── first_azimuth_line
        │   ├── first_range_sample
        │   ├── last_azimuth_line
        │   ├── last_range_sample
        │   ├── noise_azimuth_lut
        │   ├── polarization
        │   └── swath
        └── noise_range
            ├── azimuth_time
            ├── noise_range_lut
            ├── polarization
            └── slant_range_time
```
</details>


### S2 L2A
<details>
<summary>S2 L2A</summary>

```

=== S2B_MSIL2A_20260721T100559_N0512_R022_T33UWQ_20260721T143508.zarr ===
S2B_MSIL2A_20260721T100559_N0512_R022_T33UWQ_20260721T143508.zarr 🔵 (P), 🔴 (S), 🟣 (C)
├── conditions
│   ├── geometry 🔵 (P), 🔴 (S)
│   │   ├── angle
│   │   ├── band
│   │   ├── detector
│   │   ├── mean_sun_angles
│   │   ├── mean_viewing_incidence_angles
│   │   ├── spatial_ref
│   │   ├── sun_angles
│   │   ├── viewing_incidence_angles
│   │   ├── x
│   │   └── y
│   └── mask
│       ├── detector_footprint
│       │   ├── r10m 🔵 (P), 🔴 (S)
│       │   │   ├── b02
│       │   │   ├── b03
│       │   │   ├── b04
│       │   │   ├── b08
│       │   │   ├── spatial_ref
│       │   │   ├── x
│       │   │   └── y
│       │   ├── r20m 🔵 (P), 🔴 (S)
│       │   │   ├── b05
│       │   │   ├── b06
│       │   │   ├── b07
│       │   │   ├── b11
│       │   │   ├── b12
│       │   │   ├── b8a
│       │   │   ├── spatial_ref
│       │   │   ├── x
│       │   │   └── y
│       │   └── r60m 🔵 (P), 🔴 (S)
│       │       ├── b01
│       │       ├── b09
│       │       ├── b10
│       │       ├── spatial_ref
│       │       ├── x
│       │       └── y
│       ├── l1c_classification 🔵 (P), 🔴 (S), 🟢 (M), 🟣 (C)
│       │   ├── r120m 🔵 (P), 🔴 (S)
│       │   │   ├── b00
│       │   │   ├── spatial_ref
│       │   │   ├── x
│       │   │   └── y
│       │   ├── r360m 🔵 (P), 🔴 (S)
│       │   │   ├── b00
│       │   │   ├── spatial_ref
│       │   │   ├── x
│       │   │   └── y
│       │   ├── r60m 🔵 (P), 🔴 (S)
│       │   │   ├── b00
│       │   │   ├── spatial_ref
│       │   │   ├── x
│       │   │   └── y
│       │   └── r720m 🔵 (P), 🔴 (S)
│       │       ├── b00
│       │       ├── spatial_ref
│       │       ├── x
│       │       └── y
│       └── l2a_classification 🔵 (P), 🔴 (S), 🟢 (M), 🟣 (C)
│           ├── r120m 🔵 (P), 🔴 (S)
│           │   ├── scl
│           │   ├── spatial_ref
│           │   ├── x
│           │   └── y
│           ├── r20m 🔵 (P), 🔴 (S)
│           │   ├── scl
│           │   ├── spatial_ref
│           │   ├── x
│           │   └── y
│           ├── r360m 🔵 (P), 🔴 (S)
│           │   ├── scl
│           │   ├── spatial_ref
│           │   ├── x
│           │   └── y
│           ├── r60m 🔵 (P), 🔴 (S)
│           │   ├── scl
│           │   ├── spatial_ref
│           │   ├── x
│           │   └── y
│           └── r720m 🔵 (P), 🔴 (S)
│               ├── scl
│               ├── spatial_ref
│               ├── x
│               └── y
├── measurements
│   └── reflectance 🔵 (P), 🔴 (S), 🟢 (M), 🟣 (C)
│       ├── r10m 🔵 (P), 🔴 (S)
│       │   ├── b02
│       │   ├── b03
│       │   ├── b04
│       │   ├── b08
│       │   ├── spatial_ref
│       │   ├── x
│       │   └── y
│       ├── r120m 🔵 (P), 🔴 (S)
│       │   ├── b01
│       │   ├── b02
│       │   ├── b03
│       │   ├── b04
│       │   ├── b05
│       │   ├── b06
│       │   ├── b07
│       │   ├── b08
│       │   ├── b09
│       │   ├── b11
│       │   ├── b12
│       │   ├── b8a
│       │   ├── spatial_ref
│       │   ├── x
│       │   └── y
│       ├── r20m 🔵 (P), 🔴 (S)
│       │   ├── b01
│       │   ├── b02
│       │   ├── b03
│       │   ├── b04
│       │   ├── b05
│       │   ├── b06
│       │   ├── b07
│       │   ├── b08
│       │   ├── b11
│       │   ├── b12
│       │   ├── b8a
│       │   ├── spatial_ref
│       │   ├── x
│       │   └── y
│       ├── r360m 🔵 (P), 🔴 (S)
│       │   ├── b01
│       │   ├── b02
│       │   ├── b03
│       │   ├── b04
│       │   ├── b05
│       │   ├── b06
│       │   ├── b07
│       │   ├── b08
│       │   ├── b09
│       │   ├── b11
│       │   ├── b12
│       │   ├── b8a
│       │   ├── spatial_ref
│       │   ├── x
│       │   └── y
│       ├── r60m 🔵 (P), 🔴 (S)
│       │   ├── b01
│       │   ├── b02
│       │   ├── b03
│       │   ├── b04
│       │   ├── b05
│       │   ├── b06
│       │   ├── b07
│       │   ├── b08
│       │   ├── b09
│       │   ├── b11
│       │   ├── b12
│       │   ├── b8a
│       │   ├── spatial_ref
│       │   ├── x
│       │   └── y
│       └── r720m 🔵 (P), 🔴 (S)
│           ├── b01
│           ├── b02
│           ├── b03
│           ├── b04
│           ├── b05
│           ├── b06
│           ├── b07
│           ├── b08
│           ├── b09
│           ├── b11
│           ├── b12
│           ├── b8a
│           ├── spatial_ref
│           ├── x
│           └── y
└── quality
    ├── atmosphere 🔵 (P), 🔴 (S), 🟢 (M), 🟣 (C)
    │   ├── r10m 🔵 (P), 🔴 (S)
    │   │   ├── aot
    │   │   ├── spatial_ref
    │   │   ├── wvp
    │   │   ├── x
    │   │   └── y
    │   ├── r120m 🔵 (P), 🔴 (S)
    │   │   ├── aot
    │   │   ├── spatial_ref
    │   │   ├── wvp
    │   │   ├── x
    │   │   └── y
    │   ├── r20m 🔵 (P), 🔴 (S)
    │   │   ├── aot
    │   │   ├── spatial_ref
    │   │   ├── wvp
    │   │   ├── x
    │   │   └── y
    │   ├── r360m 🔵 (P), 🔴 (S)
    │   │   ├── aot
    │   │   ├── spatial_ref
    │   │   ├── wvp
    │   │   ├── x
    │   │   └── y
    │   ├── r60m 🔵 (P), 🔴 (S)
    │   │   ├── aot
    │   │   ├── spatial_ref
    │   │   ├── wvp
    │   │   ├── x
    │   │   └── y
    │   └── r720m 🔵 (P), 🔴 (S)
    │       ├── aot
    │       ├── spatial_ref
    │       ├── wvp
    │       ├── x
    │       └── y
    ├── mask
    │   ├── r10m 🔵 (P), 🔴 (S)
    │   │   ├── b02
    │   │   ├── b03
    │   │   ├── b04
    │   │   ├── b08
    │   │   ├── spatial_ref
    │   │   ├── x
    │   │   └── y
    │   ├── r20m 🔵 (P), 🔴 (S)
    │   │   ├── b05
    │   │   ├── b06
    │   │   ├── b07
    │   │   ├── b11
    │   │   ├── b12
    │   │   ├── b8a
    │   │   ├── spatial_ref
    │   │   ├── x
    │   │   └── y
    │   └── r60m 🔵 (P), 🔴 (S)
    │       ├── b01
    │       ├── b09
    │       ├── b10
    │       ├── spatial_ref
    │       ├── x
    │       └── y
    └── probability 🔵 (P), 🔴 (S), 🟢 (M), 🟣 (C)
        ├── r120m 🔵 (P), 🔴 (S)
        │   ├── cld
        │   ├── snw
        │   ├── spatial_ref
        │   ├── x
        │   └── y
        ├── r20m 🔵 (P), 🔴 (S)
        │   ├── cld
        │   ├── snw
        │   ├── spatial_ref
        │   ├── x
        │   └── y
        ├── r360m 🔵 (P), 🔴 (S)
        │   ├── cld
        │   ├── snw
        │   ├── spatial_ref
        │   ├── x
        │   └── y
        ├── r60m 🔵 (P), 🔴 (S)
        │   ├── cld
        │   ├── snw
        │   ├── spatial_ref
        │   ├── x
        │   └── y
        └── r720m 🔵 (P), 🔴 (S)
            ├── cld
            ├── snw
            ├── spatial_ref
            ├── x
            └── y
```
</details>


### S2 L1C
<details>
<summary>S2 L1C</summary>

```

=== S2C_MSIL1C_20260909T124301_N0512_R095_T27WXN_20260909T143930.zarr ===
S2C_MSIL1C_20260909T124301_N0512_R095_T27WXN_20260909T143930.zarr 🔵 (P), 🔴 (S), 🟣 (C)
├── conditions
│   ├── geometry 🔵 (P), 🔴 (S)
│   │   ├── angle
│   │   ├── band
│   │   ├── detector
│   │   ├── mean_sun_angles
│   │   ├── mean_viewing_incidence_angles
│   │   ├── spatial_ref
│   │   ├── sun_angles
│   │   ├── viewing_incidence_angles
│   │   ├── x
│   │   └── y
│   └── mask
│       ├── detector_footprint
│       │   ├── r10m 🔵 (P), 🔴 (S)
│       │   │   ├── b02
│       │   │   ├── b03
│       │   │   ├── b04
│       │   │   ├── b08
│       │   │   ├── spatial_ref
│       │   │   ├── x
│       │   │   └── y
│       │   ├── r20m 🔵 (P), 🔴 (S)
│       │   │   ├── b05
│       │   │   ├── b06
│       │   │   ├── b07
│       │   │   ├── b11
│       │   │   ├── b12
│       │   │   ├── b8a
│       │   │   ├── spatial_ref
│       │   │   ├── x
│       │   │   └── y
│       │   └── r60m 🔵 (P), 🔴 (S)
│       │       ├── b01
│       │       ├── b09
│       │       ├── b10
│       │       ├── spatial_ref
│       │       ├── x
│       │       └── y
│       └── l1c_classification 🔵 (P), 🔴 (S), 🟢 (M), 🟣 (C)
│           ├── r120m 🔵 (P), 🔴 (S)
│           │   ├── b00
│           │   ├── spatial_ref
│           │   ├── x
│           │   └── y
│           ├── r360m 🔵 (P), 🔴 (S)
│           │   ├── b00
│           │   ├── spatial_ref
│           │   ├── x
│           │   └── y
│           ├── r60m 🔵 (P), 🔴 (S)
│           │   ├── b00
│           │   ├── spatial_ref
│           │   ├── x
│           │   └── y
│           └── r720m 🔵 (P), 🔴 (S)
│               ├── b00
│               ├── spatial_ref
│               ├── x
│               └── y
├── measurements
│   └── reflectance 🔵 (P), 🔴 (S), 🟢 (M), 🟣 (C)
│       ├── r10m 🔵 (P), 🔴 (S)
│       │   ├── b02
│       │   ├── b03
│       │   ├── b04
│       │   ├── b08
│       │   ├── spatial_ref
│       │   ├── x
│       │   └── y
│       ├── r120m 🔵 (P), 🔴 (S)
│       │   ├── b01
│       │   ├── b02
│       │   ├── b03
│       │   ├── b04
│       │   ├── b05
│       │   ├── b06
│       │   ├── b07
│       │   ├── b08
│       │   ├── b09
│       │   ├── b10
│       │   ├── b11
│       │   ├── b12
│       │   ├── b8a
│       │   ├── spatial_ref
│       │   ├── x
│       │   └── y
│       ├── r20m 🔵 (P), 🔴 (S)
│       │   ├── b02
│       │   ├── b03
│       │   ├── b04
│       │   ├── b05
│       │   ├── b06
│       │   ├── b07
│       │   ├── b08
│       │   ├── b11
│       │   ├── b12
│       │   ├── b8a
│       │   ├── spatial_ref
│       │   ├── x
│       │   └── y
│       ├── r360m 🔵 (P), 🔴 (S)
│       │   ├── b01
│       │   ├── b02
│       │   ├── b03
│       │   ├── b04
│       │   ├── b05
│       │   ├── b06
│       │   ├── b07
│       │   ├── b08
│       │   ├── b09
│       │   ├── b10
│       │   ├── b11
│       │   ├── b12
│       │   ├── b8a
│       │   ├── spatial_ref
│       │   ├── x
│       │   └── y
│       ├── r60m 🔵 (P), 🔴 (S)
│       │   ├── b01
│       │   ├── b02
│       │   ├── b03
│       │   ├── b04
│       │   ├── b05
│       │   ├── b06
│       │   ├── b07
│       │   ├── b08
│       │   ├── b09
│       │   ├── b10
│       │   ├── b11
│       │   ├── b12
│       │   ├── b8a
│       │   ├── spatial_ref
│       │   ├── x
│       │   └── y
│       └── r720m 🔵 (P), 🔴 (S)
│           ├── b01
│           ├── b02
│           ├── b03
│           ├── b04
│           ├── b05
│           ├── b06
│           ├── b07
│           ├── b08
│           ├── b09
│           ├── b10
│           ├── b11
│           ├── b12
│           ├── b8a
│           ├── spatial_ref
│           ├── x
│           └── y
└── quality
    └── mask
        ├── r10m 🔵 (P), 🔴 (S)
        │   ├── b02
        │   ├── b03
        │   ├── b04
        │   ├── b08
        │   ├── spatial_ref
        │   ├── x
        │   └── y
        ├── r20m 🔵 (P), 🔴 (S)
        │   ├── b05
        │   ├── b06
        │   ├── b07
        │   ├── b11
        │   ├── b12
        │   ├── b8a
        │   ├── spatial_ref
        │   ├── x
        │   └── y
        └── r60m 🔵 (P), 🔴 (S)
            ├── b01
            ├── b09
            ├── b10
            ├── spatial_ref
            ├── x
            └── y
```
</details>

### S3 OLCI LFR
<details>
<summary>S3 OLCI LFR</summary>

```

=== S3A_OL_2_LFR____20260916T095057_20260916T095357_20260916T120650_0179_144_079_2160_PS1_O_NR_003.zarr ===
S3A_OL_2_LFR____20260916T095057_20260916T095357_20260916T120650_0179_144_079_2160_PS1_O_NR_003.zarr 🔵 (P), 🔴 (S), 🟣 (C)
├── conditions
│   ├── geometry
│   │   ├── latitude
│   │   ├── longitude
│   │   ├── oaa
│   │   ├── oza
│   │   ├── saa
│   │   └── sza
│   ├── image
│   │   ├── altitude
│   │   ├── detector_index
│   │   ├── frame_offset
│   │   ├── latitude
│   │   ├── longitude
│   │   └── time_stamp
│   ├── instrument
│   │   ├── fwhm
│   │   ├── lambda0
│   │   ├── relative_spectral_covariance
│   │   └── solar_flux
│   └── meteorology
│       ├── horizontal_wind
│       ├── humidity
│       ├── latitude
│       ├── longitude
│       ├── pressure_level
│       ├── sea_level_pressure
│       ├── temperature_profile
│       ├── total_columnar_water_vapour
│       ├── total_ozone
│       └── wind_vector
├── measurements 🟢 (M), 🟣 (C)
│   ├── r0
│   │   ├── altitude
│   │   ├── gifapar
│   │   ├── iwv
│   │   ├── latitude
│   │   ├── longitude
│   │   ├── otci
│   │   ├── rc681
│   │   ├── rc865
│   │   └── time_stamp
│   ├── r1
│   │   ├── altitude
│   │   ├── gifapar
│   │   ├── iwv
│   │   ├── latitude
│   │   ├── longitude
│   │   ├── otci
│   │   ├── rc681
│   │   ├── rc865
│   │   └── time_stamp
│   ├── r2
│   │   ├── altitude
│   │   ├── gifapar
│   │   ├── iwv
│   │   ├── latitude
│   │   ├── longitude
│   │   ├── otci
│   │   ├── rc681
│   │   ├── rc865
│   │   └── time_stamp
│   └── r3
│       ├── altitude
│       ├── gifapar
│       ├── iwv
│       ├── latitude
│       ├── longitude
│       ├── otci
│       ├── rc681
│       ├── rc865
│       └── time_stamp
└── quality
    ├── altitude
    ├── gifapar_unc
    ├── iwv_unc
    ├── latitude
    ├── longitude
    ├── lqsf
    ├── otci_quality_flags
    ├── otci_unc
    ├── rc681_unc
    ├── rc865_unc
    └── time_stamp
```
</details>

### S3 OLCI LRR
<details>
<summary>S3 OLCI LRR</summary>

```
=== S3A_OL_2_LRR____20260915T100712_20260915T105125_20260915T122949_2653_144_065______PS1_O_NR_003.zarr ===
S3A_OL_2_LRR____20260915T100712_20260915T105125_20260915T122949_2653_144_065______PS1_O_NR_003.zarr 🔵 (P), 🔴 (S), 🟣 (C)
├── conditions
│   ├── geometry
│   │   ├── latitude
│   │   ├── longitude
│   │   ├── oaa
│   │   ├── oza
│   │   ├── saa
│   │   └── sza
│   ├── image
│   │   ├── altitude
│   │   ├── detector_index
│   │   ├── frame_offset
│   │   ├── latitude
│   │   ├── longitude
│   │   └── time_stamp
│   ├── instrument
│   │   ├── fwhm
│   │   ├── lambda0
│   │   ├── relative_spectral_covariance
│   │   └── solar_flux
│   └── meteorology
│       ├── horizontal_wind
│       ├── humidity
│       ├── latitude
│       ├── longitude
│       ├── pressure_level
│       ├── sea_level_pressure
│       ├── temperature_profile
│       ├── total_columnar_water_vapour
│       ├── total_ozone
│       └── wind_vector
├── measurements 🟢 (M), 🟣 (C)
│   ├── r0
│   │   ├── altitude
│   │   ├── gifapar
│   │   ├── iwv
│   │   ├── latitude
│   │   ├── longitude
│   │   ├── otci
│   │   ├── rc681
│   │   ├── rc865
│   │   └── time_stamp
│   ├── r1
│   │   ├── altitude
│   │   ├── gifapar
│   │   ├── iwv
│   │   ├── latitude
│   │   ├── longitude
│   │   ├── otci
│   │   ├── rc681
│   │   ├── rc865
│   │   └── time_stamp
│   └── r2
│       ├── altitude
│       ├── gifapar
│       ├── iwv
│       ├── latitude
│       ├── longitude
│       ├── otci
│       ├── rc681
│       ├── rc865
│       └── time_stamp
└── quality
    ├── altitude
    ├── gifapar_unc
    ├── iwv_unc
    ├── latitude
    ├── longitude
    ├── lqsf
    ├── otci_quality_flags
    ├── otci_unc
    ├── rc681_unc
    ├── rc865_unc
    └── time_stamp
```
</details>


### S3 OLCI EFR
<details>
<summary>S3 OLCI EFR</summary>

```
=== S3B_OL_1_EFR____20260923T093057_20260923T093357_20260923T113901_0179_125_036_2160_ESA_O_NR_004.zarr ===
S3B_OL_1_EFR____20260923T093057_20260923T093357_20260923T113901_0179_125_036_2160_ESA_O_NR_004.zarr 🔵 (P), 🔴 (S), 🟣 (C)
├── conditions
│   ├── geometry
│   │   ├── latitude
│   │   ├── longitude
│   │   ├── oaa
│   │   ├── oza
│   │   ├── saa
│   │   └── sza
│   ├── image
│   │   ├── altitude
│   │   ├── detector_index
│   │   ├── frame_offset
│   │   ├── latitude
│   │   ├── longitude
│   │   └── time_stamp
│   ├── instrument
│   │   ├── detectors
│   │   ├── fwhm
│   │   ├── lambda0
│   │   ├── relative_spectral_covariance
│   │   └── solar_flux
│   ├── meteorology
│   │   ├── atmospheric_temperature_profile
│   │   ├── horizontal_wind
│   │   ├── humidity
│   │   ├── latitude
│   │   ├── longitude
│   │   ├── pressure_level
│   │   ├── sea_level_pressure
│   │   ├── total_columnar_water_vapour
│   │   ├── total_ozone
│   │   └── wind_vector
│   └── orphans
│       ├── altitude
│       ├── detector_index
│       ├── frame_offset
│       ├── latitude
│       ├── longitude
│       ├── nb_removed_pixels
│       ├── removed_pixels
│       └── sza
├── measurements 🟢 (M), 🟣 (C)
│   ├── orphans
│   │   ├── altitude
│   │   ├── latitude
│   │   ├── longitude
│   │   ├── oa01_radiance
│   │   ├── oa02_radiance
│   │   ├── oa03_radiance
│   │   ├── oa04_radiance
│   │   ├── oa05_radiance
│   │   ├── oa06_radiance
│   │   ├── oa07_radiance
│   │   ├── oa08_radiance
│   │   ├── oa09_radiance
│   │   ├── oa10_radiance
│   │   ├── oa11_radiance
│   │   ├── oa12_radiance
│   │   ├── oa13_radiance
│   │   ├── oa14_radiance
│   │   ├── oa15_radiance
│   │   ├── oa16_radiance
│   │   ├── oa17_radiance
│   │   ├── oa18_radiance
│   │   ├── oa19_radiance
│   │   ├── oa20_radiance
│   │   ├── oa21_radiance
│   │   └── removed_pixels
│   ├── r0
│   │   ├── altitude
│   │   ├── latitude
│   │   ├── longitude
│   │   ├── oa01_radiance
│   │   ├── oa02_radiance
│   │   ├── oa03_radiance
│   │   ├── oa04_radiance
│   │   ├── oa05_radiance
│   │   ├── oa06_radiance
│   │   ├── oa07_radiance
│   │   ├── oa08_radiance
│   │   ├── oa09_radiance
│   │   ├── oa10_radiance
│   │   ├── oa11_radiance
│   │   ├── oa12_radiance
│   │   ├── oa13_radiance
│   │   ├── oa14_radiance
│   │   ├── oa15_radiance
│   │   ├── oa16_radiance
│   │   ├── oa17_radiance
│   │   ├── oa18_radiance
│   │   ├── oa19_radiance
│   │   ├── oa20_radiance
│   │   ├── oa21_radiance
│   │   └── time_stamp
│   ├── r1
│   │   ├── altitude
│   │   ├── latitude
│   │   ├── longitude
│   │   ├── oa01_radiance
│   │   ├── oa02_radiance
│   │   ├── oa03_radiance
│   │   ├── oa04_radiance
│   │   ├── oa05_radiance
│   │   ├── oa06_radiance
│   │   ├── oa07_radiance
│   │   ├── oa08_radiance
│   │   ├── oa09_radiance
│   │   ├── oa10_radiance
│   │   ├── oa11_radiance
│   │   ├── oa12_radiance
│   │   ├── oa13_radiance
│   │   ├── oa14_radiance
│   │   ├── oa15_radiance
│   │   ├── oa16_radiance
│   │   ├── oa17_radiance
│   │   ├── oa18_radiance
│   │   ├── oa19_radiance
│   │   ├── oa20_radiance
│   │   ├── oa21_radiance
│   │   └── time_stamp
│   ├── r2
│   │   ├── altitude
│   │   ├── latitude
│   │   ├── longitude
│   │   ├── oa01_radiance
│   │   ├── oa02_radiance
│   │   ├── oa03_radiance
│   │   ├── oa04_radiance
│   │   ├── oa05_radiance
│   │   ├── oa06_radiance
│   │   ├── oa07_radiance
│   │   ├── oa08_radiance
│   │   ├── oa09_radiance
│   │   ├── oa10_radiance
│   │   ├── oa11_radiance
│   │   ├── oa12_radiance
│   │   ├── oa13_radiance
│   │   ├── oa14_radiance
│   │   ├── oa15_radiance
│   │   ├── oa16_radiance
│   │   ├── oa17_radiance
│   │   ├── oa18_radiance
│   │   ├── oa19_radiance
│   │   ├── oa20_radiance
│   │   ├── oa21_radiance
│   │   └── time_stamp
│   └── r3
│       ├── altitude
│       ├── latitude
│       ├── longitude
│       ├── oa01_radiance
│       ├── oa02_radiance
│       ├── oa03_radiance
│       ├── oa04_radiance
│       ├── oa05_radiance
│       ├── oa06_radiance
│       ├── oa07_radiance
│       ├── oa08_radiance
│       ├── oa09_radiance
│       ├── oa10_radiance
│       ├── oa11_radiance
│       ├── oa12_radiance
│       ├── oa13_radiance
│       ├── oa14_radiance
│       ├── oa15_radiance
│       ├── oa16_radiance
│       ├── oa17_radiance
│       ├── oa18_radiance
│       ├── oa19_radiance
│       ├── oa20_radiance
│       ├── oa21_radiance
│       └── time_stamp
└── quality
    ├── altitude
    ├── latitude
    ├── longitude
    ├── oa01_radiance_unc
    ├── oa02_radiance_unc
    ├── oa03_radiance_unc
    ├── oa04_radiance_unc
    ├── oa05_radiance_unc
    ├── oa06_radiance_unc
    ├── oa07_radiance_unc
    ├── oa08_radiance_unc
    ├── oa09_radiance_unc
    ├── oa10_radiance_unc
    ├── oa11_radiance_unc
    ├── oa12_radiance_unc
    ├── oa13_radiance_unc
    ├── oa14_radiance_unc
    ├── oa15_radiance_unc
    ├── oa16_radiance_unc
    ├── oa17_radiance_unc
    ├── oa18_radiance_unc
    ├── oa19_radiance_unc
    ├── oa20_radiance_unc
    ├── oa21_radiance_unc
    ├── orphans
    │   ├── altitude
    │   ├── latitude
    │   ├── longitude
    │   ├── oa01_radiance_unc
    │   ├── oa02_radiance_unc
    │   ├── oa03_radiance_unc
    │   ├── oa04_radiance_unc
    │   ├── oa05_radiance_unc
    │   ├── oa06_radiance_unc
    │   ├── oa07_radiance_unc
    │   ├── oa08_radiance_unc
    │   ├── oa09_radiance_unc
    │   ├── oa10_radiance_unc
    │   ├── oa11_radiance_unc
    │   ├── oa12_radiance_unc
    │   ├── oa13_radiance_unc
    │   ├── oa14_radiance_unc
    │   ├── oa15_radiance_unc
    │   ├── oa16_radiance_unc
    │   ├── oa17_radiance_unc
    │   ├── oa18_radiance_unc
    │   ├── oa19_radiance_unc
    │   ├── oa20_radiance_unc
    │   ├── oa21_radiance_unc
    │   ├── quality_flags
    │   └── removed_pixels
    ├── quality_flags
    └── time_stamp
```
</details>

### S3 OLCI ERR
<details>
<summary>S3 OLCI ERR</summary>

```
=== S3B_OL_1_ERR____20260728T071230_20260728T075648_20260728T095240_2658_122_377______ESA_O_NR_004.zarr ===
S3B_OL_1_ERR____20260728T071230_20260728T075648_20260728T095240_2658_122_377______ESA_O_NR_004.zarr 🔵 (P), 🔴 (S), 🟣 (C)
├── conditions
│   ├── geometry
│   │   ├── latitude
│   │   ├── longitude
│   │   ├── oaa
│   │   ├── oza
│   │   ├── saa
│   │   └── sza
│   ├── image
│   │   ├── altitude
│   │   ├── detector_index
│   │   ├── frame_offset
│   │   ├── latitude
│   │   ├── longitude
│   │   └── time_stamp
│   ├── instrument
│   │   ├── detectors
│   │   ├── fwhm
│   │   ├── lambda0
│   │   ├── relative_spectral_covariance
│   │   └── solar_flux
│   └── meteorology
│       ├── atmospheric_temperature_profile
│       ├── horizontal_wind
│       ├── humidity
│       ├── latitude
│       ├── longitude
│       ├── pressure_level
│       ├── sea_level_pressure
│       ├── total_columnar_water_vapour
│       ├── total_ozone
│       └── wind_vector
├── measurements 🟢 (M), 🟣 (C)
│   ├── r0
│   │   ├── altitude
│   │   ├── latitude
│   │   ├── longitude
│   │   ├── oa01_radiance
│   │   ├── oa02_radiance
│   │   ├── oa03_radiance
│   │   ├── oa04_radiance
│   │   ├── oa05_radiance
│   │   ├── oa06_radiance
│   │   ├── oa07_radiance
│   │   ├── oa08_radiance
│   │   ├── oa09_radiance
│   │   ├── oa10_radiance
│   │   ├── oa11_radiance
│   │   ├── oa12_radiance
│   │   ├── oa13_radiance
│   │   ├── oa14_radiance
│   │   ├── oa15_radiance
│   │   ├── oa16_radiance
│   │   ├── oa17_radiance
│   │   ├── oa18_radiance
│   │   ├── oa19_radiance
│   │   ├── oa20_radiance
│   │   ├── oa21_radiance
│   │   └── time_stamp
│   ├── r1
│   │   ├── altitude
│   │   ├── latitude
│   │   ├── longitude
│   │   ├── oa01_radiance
│   │   ├── oa02_radiance
│   │   ├── oa03_radiance
│   │   ├── oa04_radiance
│   │   ├── oa05_radiance
│   │   ├── oa06_radiance
│   │   ├── oa07_radiance
│   │   ├── oa08_radiance
│   │   ├── oa09_radiance
│   │   ├── oa10_radiance
│   │   ├── oa11_radiance
│   │   ├── oa12_radiance
│   │   ├── oa13_radiance
│   │   ├── oa14_radiance
│   │   ├── oa15_radiance
│   │   ├── oa16_radiance
│   │   ├── oa17_radiance
│   │   ├── oa18_radiance
│   │   ├── oa19_radiance
│   │   ├── oa20_radiance
│   │   ├── oa21_radiance
│   │   └── time_stamp
│   └── r2
│       ├── altitude
│       ├── latitude
│       ├── longitude
│       ├── oa01_radiance
│       ├── oa02_radiance
│       ├── oa03_radiance
│       ├── oa04_radiance
│       ├── oa05_radiance
│       ├── oa06_radiance
│       ├── oa07_radiance
│       ├── oa08_radiance
│       ├── oa09_radiance
│       ├── oa10_radiance
│       ├── oa11_radiance
│       ├── oa12_radiance
│       ├── oa13_radiance
│       ├── oa14_radiance
│       ├── oa15_radiance
│       ├── oa16_radiance
│       ├── oa17_radiance
│       ├── oa18_radiance
│       ├── oa19_radiance
│       ├── oa20_radiance
│       ├── oa21_radiance
│       └── time_stamp
└── quality
    ├── altitude
    ├── latitude
    ├── longitude
    ├── oa01_radiance_unc
    ├── oa02_radiance_unc
    ├── oa03_radiance_unc
    ├── oa04_radiance_unc
    ├── oa05_radiance_unc
    ├── oa06_radiance_unc
    ├── oa07_radiance_unc
    ├── oa08_radiance_unc
    ├── oa09_radiance_unc
    ├── oa10_radiance_unc
    ├── oa11_radiance_unc
    ├── oa12_radiance_unc
    ├── oa13_radiance_unc
    ├── oa14_radiance_unc
    ├── oa15_radiance_unc
    ├── oa16_radiance_unc
    ├── oa17_radiance_unc
    ├── oa18_radiance_unc
    ├── oa19_radiance_unc
    ├── oa20_radiance_unc
    ├── oa21_radiance_unc
    ├── quality_flags
    └── time_stamp
```
</details>


### S3 SLSTR RBT
<details>
<summary>S3 SLSTR RBT</summary>

```

=== S3A_SL_1_RBT____20241224T203525_20241224T203825_20241226T064306_0179_120_328_0900_PS1_O_NT_004.zarr ===
S3A_SL_1_RBT____20241224T203525_20241224T203825_20241226T064306_0179_120_328_0900_PS1_O_NT_004.zarr 🔵 (P), 🔴 (S), 🟣 (C)
├── conditions
│   ├── geometry_tn
│   │   ├── columns
│   │   ├── latitude
│   │   ├── longitude
│   │   ├── rows
│   │   ├── sat_azimuth_tn
│   │   ├── sat_path_tn
│   │   ├── sat_zenith_tn
│   │   ├── solar_azimuth_tn
│   │   ├── solar_path_tn
│   │   ├── solar_zenith_tn
│   │   ├── x
│   │   └── y
│   ├── geometry_to
│   │   ├── columns
│   │   ├── rows
│   │   ├── sat_azimuth_to
│   │   ├── sat_path_to
│   │   ├── sat_zenith_to
│   │   ├── solar_azimuth_to
│   │   ├── solar_path_to
│   │   └── solar_zenith_to
│   ├── instrument
│   │   ├── anadir
│   │   │   ├── s1
│   │   │   │   ├── integrators
│   │   │   │   ├── s1_band_centre_an
│   │   │   │   ├── s1_bandwidth_an
│   │   │   │   ├── s1_cal_gain_an
│   │   │   │   ├── s1_cal_offset_an
│   │   │   │   ├── s1_dl_bb_an
│   │   │   │   ├── s1_dl_viscal_an
│   │   │   │   ├── s1_fee_offset_an
│   │   │   │   ├── s1_fee_oversampling_factor_an
│   │   │   │   ├── s1_l_bb_an
│   │   │   │   ├── s1_l_viscal_an
│   │   │   │   ├── s1_radiometric_uncertainty_an
│   │   │   │   ├── s1_scene_radiance_an
│   │   │   │   ├── s1_solar_irradiance_an
│   │   │   │   └── s1_t_detector_an
│   │   │   ├── s2
│   │   │   │   ├── integrators
│   │   │   │   ├── s2_band_centre_an
│   │   │   │   ├── s2_bandwidth_an
│   │   │   │   ├── s2_cal_gain_an
│   │   │   │   ├── s2_cal_offset_an
│   │   │   │   ├── s2_dl_bb_an
│   │   │   │   ├── s2_dl_viscal_an
│   │   │   │   ├── s2_fee_offset_an
│   │   │   │   ├── s2_fee_oversampling_factor_an
│   │   │   │   ├── s2_l_bb_an
│   │   │   │   ├── s2_l_viscal_an
│   │   │   │   ├── s2_radiometric_uncertainty_an
│   │   │   │   ├── s2_scene_radiance_an
│   │   │   │   ├── s2_solar_irradiance_an
│   │   │   │   └── s2_t_detector_an
│   │   │   ├── s3
│   │   │   │   ├── integrators
│   │   │   │   ├── s3_band_centre_an
│   │   │   │   ├── s3_bandwidth_an
│   │   │   │   ├── s3_cal_gain_an
│   │   │   │   ├── s3_cal_offset_an
│   │   │   │   ├── s3_dl_bb_an
│   │   │   │   ├── s3_dl_viscal_an
│   │   │   │   ├── s3_fee_offset_an
│   │   │   │   ├── s3_fee_oversampling_factor_an
│   │   │   │   ├── s3_l_bb_an
│   │   │   │   ├── s3_l_viscal_an
│   │   │   │   ├── s3_radiometric_uncertainty_an
│   │   │   │   ├── s3_scene_radiance_an
│   │   │   │   ├── s3_solar_irradiance_an
│   │   │   │   └── s3_t_detector_an
│   │   │   ├── s4
│   │   │   │   ├── integrators
│   │   │   │   ├── s4_band_centre_an
│   │   │   │   ├── s4_bandwidth_an
│   │   │   │   ├── s4_cal_gain_an
│   │   │   │   ├── s4_cal_offset_an
│   │   │   │   ├── s4_dl_bb_an
│   │   │   │   ├── s4_dl_viscal_an
│   │   │   │   ├── s4_fee_offset_an
│   │   │   │   ├── s4_fee_oversampling_factor_an
│   │   │   │   ├── s4_fee_voltage_reference_an
│   │   │   │   ├── s4_l_bb_an
│   │   │   │   ├── s4_l_viscal_an
│   │   │   │   ├── s4_radiometric_uncertainty_an
│   │   │   │   ├── s4_scene_radiance_an
│   │   │   │   ├── s4_solar_irradiance_an
│   │   │   │   ├── s4_t_det_coarse_an
│   │   │   │   └── s4_t_detector_an
│   │   │   ├── s5
│   │   │   │   ├── integrators
│   │   │   │   ├── s5_band_centre_an
│   │   │   │   ├── s5_bandwidth_an
│   │   │   │   ├── s5_cal_gain_an
│   │   │   │   ├── s5_cal_offset_an
│   │   │   │   ├── s5_dl_bb_an
│   │   │   │   ├── s5_dl_viscal_an
│   │   │   │   ├── s5_fee_offset_an
│   │   │   │   ├── s5_fee_oversampling_factor_an
│   │   │   │   ├── s5_fee_voltage_reference_an
│   │   │   │   ├── s5_l_bb_an
│   │   │   │   ├── s5_l_viscal_an
│   │   │   │   ├── s5_radiometric_uncertainty_an
│   │   │   │   ├── s5_scene_radiance_an
│   │   │   │   ├── s5_solar_irradiance_an
│   │   │   │   ├── s5_t_det_coarse_an
│   │   │   │   └── s5_t_detector_an
│   │   │   └── s6
│   │   │       ├── integrators
│   │   │       ├── s6_band_centre_an
│   │   │       ├── s6_bandwidth_an
│   │   │       ├── s6_cal_gain_an
│   │   │       ├── s6_cal_offset_an
│   │   │       ├── s6_dl_bb_an
│   │   │       ├── s6_dl_viscal_an
│   │   │       ├── s6_fee_offset_an
│   │   │       ├── s6_fee_oversampling_factor_an
│   │   │       ├── s6_fee_voltage_reference_an
│   │   │       ├── s6_l_bb_an
│   │   │       ├── s6_l_viscal_an
│   │   │       ├── s6_radiometric_uncertainty_an
│   │   │       ├── s6_scene_radiance_an
│   │   │       ├── s6_solar_irradiance_an
│   │   │       ├── s6_t_det_coarse_an
│   │   │       └── s6_t_detector_an
│   │   ├── aoblique
│   │   │   ├── s1
│   │   │   │   ├── integrators
│   │   │   │   ├── s1_band_centre_ao
│   │   │   │   ├── s1_bandwidth_ao
│   │   │   │   ├── s1_cal_gain_ao
│   │   │   │   ├── s1_cal_offset_ao
│   │   │   │   ├── s1_dl_bb_ao
│   │   │   │   ├── s1_dl_viscal_ao
│   │   │   │   ├── s1_fee_offset_ao
│   │   │   │   ├── s1_fee_oversampling_factor_ao
│   │   │   │   ├── s1_l_bb_ao
│   │   │   │   ├── s1_l_viscal_ao
│   │   │   │   ├── s1_radiometric_uncertainty_ao
│   │   │   │   ├── s1_scene_radiance_ao
│   │   │   │   ├── s1_solar_irradiance_ao
│   │   │   │   └── s1_t_detector_ao
│   │   │   ├── s2
│   │   │   │   ├── integrators
│   │   │   │   ├── s2_band_centre_ao
│   │   │   │   ├── s2_bandwidth_ao
│   │   │   │   ├── s2_cal_gain_ao
│   │   │   │   ├── s2_cal_offset_ao
│   │   │   │   ├── s2_dl_bb_ao
│   │   │   │   ├── s2_dl_viscal_ao
│   │   │   │   ├── s2_fee_offset_ao
│   │   │   │   ├── s2_fee_oversampling_factor_ao
│   │   │   │   ├── s2_l_bb_ao
│   │   │   │   ├── s2_l_viscal_ao
│   │   │   │   ├── s2_radiometric_uncertainty_ao
│   │   │   │   ├── s2_scene_radiance_ao
│   │   │   │   ├── s2_solar_irradiance_ao
│   │   │   │   └── s2_t_detector_ao
│   │   │   ├── s3
│   │   │   │   ├── integrators
│   │   │   │   ├── s3_band_centre_ao
│   │   │   │   ├── s3_bandwidth_ao
│   │   │   │   ├── s3_cal_gain_ao
│   │   │   │   ├── s3_cal_offset_ao
│   │   │   │   ├── s3_dl_bb_ao
│   │   │   │   ├── s3_dl_viscal_ao
│   │   │   │   ├── s3_fee_offset_ao
│   │   │   │   ├── s3_fee_oversampling_factor_ao
│   │   │   │   ├── s3_l_bb_ao
│   │   │   │   ├── s3_l_viscal_ao
│   │   │   │   ├── s3_radiometric_uncertainty_ao
│   │   │   │   ├── s3_scene_radiance_ao
│   │   │   │   ├── s3_solar_irradiance_ao
│   │   │   │   └── s3_t_detector_ao
│   │   │   ├── s4
│   │   │   │   ├── integrators
│   │   │   │   ├── s4_band_centre_ao
│   │   │   │   ├── s4_bandwidth_ao
│   │   │   │   ├── s4_cal_gain_ao
│   │   │   │   ├── s4_cal_offset_ao
│   │   │   │   ├── s4_dl_bb_ao
│   │   │   │   ├── s4_dl_viscal_ao
│   │   │   │   ├── s4_fee_offset_ao
│   │   │   │   ├── s4_fee_oversampling_factor_ao
│   │   │   │   ├── s4_fee_voltage_reference_ao
│   │   │   │   ├── s4_l_bb_ao
│   │   │   │   ├── s4_l_viscal_ao
│   │   │   │   ├── s4_radiometric_uncertainty_ao
│   │   │   │   ├── s4_scene_radiance_ao
│   │   │   │   ├── s4_solar_irradiance_ao
│   │   │   │   ├── s4_t_det_coarse_ao
│   │   │   │   └── s4_t_detector_ao
│   │   │   ├── s5
│   │   │   │   ├── integrators
│   │   │   │   ├── s5_band_centre_ao
│   │   │   │   ├── s5_bandwidth_ao
│   │   │   │   ├── s5_cal_gain_ao
│   │   │   │   ├── s5_cal_offset_ao
│   │   │   │   ├── s5_dl_bb_ao
│   │   │   │   ├── s5_dl_viscal_ao
│   │   │   │   ├── s5_fee_offset_ao
│   │   │   │   ├── s5_fee_oversampling_factor_ao
│   │   │   │   ├── s5_fee_voltage_reference_ao
│   │   │   │   ├── s5_l_bb_ao
│   │   │   │   ├── s5_l_viscal_ao
│   │   │   │   ├── s5_radiometric_uncertainty_ao
│   │   │   │   ├── s5_scene_radiance_ao
│   │   │   │   ├── s5_solar_irradiance_ao
│   │   │   │   ├── s5_t_det_coarse_ao
│   │   │   │   └── s5_t_detector_ao
│   │   │   └── s6
│   │   │       ├── integrators
│   │   │       ├── s6_band_centre_ao
│   │   │       ├── s6_bandwidth_ao
│   │   │       ├── s6_cal_gain_ao
│   │   │       ├── s6_cal_offset_ao
│   │   │       ├── s6_dl_bb_ao
│   │   │       ├── s6_dl_viscal_ao
│   │   │       ├── s6_fee_offset_ao
│   │   │       ├── s6_fee_oversampling_factor_ao
│   │   │       ├── s6_fee_voltage_reference_ao
│   │   │       ├── s6_l_bb_ao
│   │   │       ├── s6_l_viscal_ao
│   │   │       ├── s6_radiometric_uncertainty_ao
│   │   │       ├── s6_scene_radiance_ao
│   │   │       ├── s6_solar_irradiance_ao
│   │   │       ├── s6_t_det_coarse_ao
│   │   │       └── s6_t_detector_ao
│   │   ├── bnadir
│   │   │   ├── s4
│   │   │   │   ├── integrators
│   │   │   │   ├── s4_band_centre_bn
│   │   │   │   ├── s4_bandwidth_bn
│   │   │   │   ├── s4_cal_gain_bn
│   │   │   │   ├── s4_cal_offset_bn
│   │   │   │   ├── s4_dl_bb_bn
│   │   │   │   ├── s4_dl_viscal_bn
│   │   │   │   ├── s4_fee_offset_bn
│   │   │   │   ├── s4_fee_oversampling_factor_bn
│   │   │   │   ├── s4_fee_voltage_reference_bn
│   │   │   │   ├── s4_l_bb_bn
│   │   │   │   ├── s4_l_viscal_bn
│   │   │   │   ├── s4_radiometric_uncertainty_bn
│   │   │   │   ├── s4_scene_radiance_bn
│   │   │   │   ├── s4_solar_irradiance_bn
│   │   │   │   ├── s4_t_det_coarse_bn
│   │   │   │   └── s4_t_detector_bn
│   │   │   ├── s5
│   │   │   │   ├── integrators
│   │   │   │   ├── s5_band_centre_bn
│   │   │   │   ├── s5_bandwidth_bn
│   │   │   │   ├── s5_cal_gain_bn
│   │   │   │   ├── s5_cal_offset_bn
│   │   │   │   ├── s5_dl_bb_bn
│   │   │   │   ├── s5_dl_viscal_bn
│   │   │   │   ├── s5_fee_offset_bn
│   │   │   │   ├── s5_fee_oversampling_factor_bn
│   │   │   │   ├── s5_fee_voltage_reference_bn
│   │   │   │   ├── s5_l_bb_bn
│   │   │   │   ├── s5_l_viscal_bn
│   │   │   │   ├── s5_radiometric_uncertainty_bn
│   │   │   │   ├── s5_scene_radiance_bn
│   │   │   │   ├── s5_solar_irradiance_bn
│   │   │   │   ├── s5_t_det_coarse_bn
│   │   │   │   └── s5_t_detector_bn
│   │   │   └── s6
│   │   │       ├── integrators
│   │   │       ├── s6_band_centre_bn
│   │   │       ├── s6_bandwidth_bn
│   │   │       ├── s6_cal_gain_bn
│   │   │       ├── s6_cal_offset_bn
│   │   │       ├── s6_dl_bb_bn
│   │   │       ├── s6_dl_viscal_bn
│   │   │       ├── s6_fee_offset_bn
│   │   │       ├── s6_fee_oversampling_factor_bn
│   │   │       ├── s6_fee_voltage_reference_bn
│   │   │       ├── s6_l_bb_bn
│   │   │       ├── s6_l_viscal_bn
│   │   │       ├── s6_radiometric_uncertainty_bn
│   │   │       ├── s6_scene_radiance_bn
│   │   │       ├── s6_solar_irradiance_bn
│   │   │       ├── s6_t_det_coarse_bn
│   │   │       └── s6_t_detector_bn
│   │   ├── boblique
│   │   │   ├── s4
│   │   │   │   ├── integrators
│   │   │   │   ├── s4_band_centre_bo
│   │   │   │   ├── s4_bandwidth_bo
│   │   │   │   ├── s4_cal_gain_bo
│   │   │   │   ├── s4_cal_offset_bo
│   │   │   │   ├── s4_dl_bb_bo
│   │   │   │   ├── s4_dl_viscal_bo
│   │   │   │   ├── s4_fee_offset_bo
│   │   │   │   ├── s4_fee_oversampling_factor_bo
│   │   │   │   ├── s4_fee_voltage_reference_bo
│   │   │   │   ├── s4_l_bb_bo
│   │   │   │   ├── s4_l_viscal_bo
│   │   │   │   ├── s4_radiometric_uncertainty_bo
│   │   │   │   ├── s4_scene_radiance_bo
│   │   │   │   ├── s4_solar_irradiance_bo
│   │   │   │   ├── s4_t_det_coarse_bo
│   │   │   │   └── s4_t_detector_bo
│   │   │   ├── s5
│   │   │   │   ├── integrators
│   │   │   │   ├── s5_band_centre_bo
│   │   │   │   ├── s5_bandwidth_bo
│   │   │   │   ├── s5_cal_gain_bo
│   │   │   │   ├── s5_cal_offset_bo
│   │   │   │   ├── s5_dl_bb_bo
│   │   │   │   ├── s5_dl_viscal_bo
│   │   │   │   ├── s5_fee_offset_bo
│   │   │   │   ├── s5_fee_oversampling_factor_bo
│   │   │   │   ├── s5_fee_voltage_reference_bo
│   │   │   │   ├── s5_l_bb_bo
│   │   │   │   ├── s5_l_viscal_bo
│   │   │   │   ├── s5_radiometric_uncertainty_bo
│   │   │   │   ├── s5_scene_radiance_bo
│   │   │   │   ├── s5_solar_irradiance_bo
│   │   │   │   ├── s5_t_det_coarse_bo
│   │   │   │   └── s5_t_detector_bo
│   │   │   └── s6
│   │   │       ├── integrators
│   │   │       ├── s6_band_centre_bo
│   │   │       ├── s6_bandwidth_bo
│   │   │       ├── s6_cal_gain_bo
│   │   │       ├── s6_cal_offset_bo
│   │   │       ├── s6_dl_bb_bo
│   │   │       ├── s6_dl_viscal_bo
│   │   │       ├── s6_fee_offset_bo
│   │   │       ├── s6_fee_oversampling_factor_bo
│   │   │       ├── s6_fee_voltage_reference_bo
│   │   │       ├── s6_l_bb_bo
│   │   │       ├── s6_l_viscal_bo
│   │   │       ├── s6_radiometric_uncertainty_bo
│   │   │       ├── s6_scene_radiance_bo
│   │   │       ├── s6_solar_irradiance_bo
│   │   │       ├── s6_t_det_coarse_bo
│   │   │       └── s6_t_detector_bo
│   │   ├── fnadir
│   │   │   └── f1
│   │   │       ├── f1_band_centre_fn
│   │   │       ├── f1_bandwidth_fn
│   │   │       ├── f1_bb1_reference_1_fn
│   │   │       ├── f1_bb1_reference_2_fn
│   │   │       ├── f1_bb2_reference_1_fn
│   │   │       ├── f1_bb2_reference_2_fn
│   │   │       ├── f1_bbeu_5vref_fn
│   │   │       ├── f1_bbeu_bridge_ref_fn
│   │   │       ├── f1_bbeu_ground_fn
│   │   │       ├── f1_cal_gain_fn
│   │   │       ├── f1_cal_offset_fn
│   │   │       ├── f1_dt_bb1_fn
│   │   │       ├── f1_dt_bb2_fn
│   │   │       ├── f1_fee_offset_fn
│   │   │       ├── f1_radiometric_uncertainty_fn
│   │   │       ├── f1_scene_temperature_fn
│   │   │       ├── f1_t_bb1_fn
│   │   │       ├── f1_t_bb2_fn
│   │   │       ├── f1_t_det_coarse_fn
│   │   │       ├── f1_t_detector_fn
│   │   │       ├── f1_taeo_5v_scale_fn
│   │   │       ├── f1_taeo_mvprth_scale_fn
│   │   │       ├── f1_taeo_pvprth_scale_fn
│   │   │       ├── f1_taeo_vprt_scale_fn
│   │   │       └── integrators
│   │   ├── foblique
│   │   │   └── f1
│   │   │       ├── f1_band_centre_fo
│   │   │       ├── f1_bandwidth_fo
│   │   │       ├── f1_bb1_reference_1_fo
│   │   │       ├── f1_bb1_reference_2_fo
│   │   │       ├── f1_bb2_reference_1_fo
│   │   │       ├── f1_bb2_reference_2_fo
│   │   │       ├── f1_bbeu_5vref_fo
│   │   │       ├── f1_bbeu_bridge_ref_fo
│   │   │       ├── f1_bbeu_ground_fo
│   │   │       ├── f1_cal_gain_fo
│   │   │       ├── f1_cal_offset_fo
│   │   │       ├── f1_dt_bb1_fo
│   │   │       ├── f1_dt_bb2_fo
│   │   │       ├── f1_fee_offset_fo
│   │   │       ├── f1_radiometric_uncertainty_fo
│   │   │       ├── f1_scene_temperature_fo
│   │   │       ├── f1_t_bb1_fo
│   │   │       ├── f1_t_bb2_fo
│   │   │       ├── f1_t_det_coarse_fo
│   │   │       ├── f1_t_detector_fo
│   │   │       ├── f1_taeo_5v_scale_fo
│   │   │       ├── f1_taeo_mvprth_scale_fo
│   │   │       ├── f1_taeo_pvprth_scale_fo
│   │   │       ├── f1_taeo_vprt_scale_fo
│   │   │       └── integrators
│   │   ├── inadir
│   │   │   ├── f2
│   │   │   │   ├── f2_band_centre_in
│   │   │   │   ├── f2_bandwidth_in
│   │   │   │   ├── f2_bb1_reference_1_in
│   │   │   │   ├── f2_bb1_reference_2_in
│   │   │   │   ├── f2_bb2_reference_1_in
│   │   │   │   ├── f2_bb2_reference_2_in
│   │   │   │   ├── f2_bbeu_5vref_in
│   │   │   │   ├── f2_bbeu_bridge_ref_in
│   │   │   │   ├── f2_bbeu_ground_in
│   │   │   │   ├── f2_cal_gain_in
│   │   │   │   ├── f2_cal_offset_in
│   │   │   │   ├── f2_dt_bb1_in
│   │   │   │   ├── f2_dt_bb2_in
│   │   │   │   ├── f2_fee_offset_in
│   │   │   │   ├── f2_radiometric_uncertainty_in
│   │   │   │   ├── f2_scene_temperature_in
│   │   │   │   ├── f2_t_bb1_in
│   │   │   │   ├── f2_t_bb2_in
│   │   │   │   ├── f2_t_det_coarse_in
│   │   │   │   ├── f2_t_detector_in
│   │   │   │   ├── f2_taeo_5v_scale_in
│   │   │   │   ├── f2_taeo_mvprth_scale_in
│   │   │   │   ├── f2_taeo_pvprth_scale_in
│   │   │   │   ├── f2_taeo_vprt_scale_in
│   │   │   │   └── integrators
│   │   │   ├── s7
│   │   │   │   ├── integrators
│   │   │   │   ├── s7_band_centre_in
│   │   │   │   ├── s7_bandwidth_in
│   │   │   │   ├── s7_bb1_reference_1_in
│   │   │   │   ├── s7_bb1_reference_2_in
│   │   │   │   ├── s7_bb2_reference_1_in
│   │   │   │   ├── s7_bb2_reference_2_in
│   │   │   │   ├── s7_bbeu_5vref_in
│   │   │   │   ├── s7_bbeu_bridge_ref_in
│   │   │   │   ├── s7_bbeu_ground_in
│   │   │   │   ├── s7_cal_gain_in
│   │   │   │   ├── s7_cal_offset_in
│   │   │   │   ├── s7_dt_bb1_in
│   │   │   │   ├── s7_dt_bb2_in
│   │   │   │   ├── s7_fee_offset_in
│   │   │   │   ├── s7_fee_oversampling_factor_in
│   │   │   │   ├── s7_fee_voltage_reference_in
│   │   │   │   ├── s7_radiometric_uncertainty_in
│   │   │   │   ├── s7_scene_temperature_in
│   │   │   │   ├── s7_t_bb1_in
│   │   │   │   ├── s7_t_bb2_in
│   │   │   │   ├── s7_t_det_coarse_in
│   │   │   │   ├── s7_t_detector_in
│   │   │   │   ├── s7_taeo_5v_scale_in
│   │   │   │   ├── s7_taeo_mvprth_scale_in
│   │   │   │   ├── s7_taeo_pvprth_scale_in
│   │   │   │   ├── s7_taeo_vprt_scale_in
│   │   │   │   └── s7_vdg_in
│   │   │   ├── s8
│   │   │   │   ├── integrators
│   │   │   │   ├── s8_band_centre_in
│   │   │   │   ├── s8_bandwidth_in
│   │   │   │   ├── s8_bb1_reference_1_in
│   │   │   │   ├── s8_bb1_reference_2_in
│   │   │   │   ├── s8_bb2_reference_1_in
│   │   │   │   ├── s8_bb2_reference_2_in
│   │   │   │   ├── s8_bbeu_5vref_in
│   │   │   │   ├── s8_bbeu_bridge_ref_in
│   │   │   │   ├── s8_bbeu_ground_in
│   │   │   │   ├── s8_cal_gain_in
│   │   │   │   ├── s8_cal_offset_in
│   │   │   │   ├── s8_dt_bb1_in
│   │   │   │   ├── s8_dt_bb2_in
│   │   │   │   ├── s8_fee_offset_in
│   │   │   │   ├── s8_fee_oversampling_factor_in
│   │   │   │   ├── s8_radiometric_uncertainty_in
│   │   │   │   ├── s8_scene_temperature_in
│   │   │   │   ├── s8_t_bb1_in
│   │   │   │   ├── s8_t_bb2_in
│   │   │   │   ├── s8_t_det_coarse_in
│   │   │   │   ├── s8_t_detector_in
│   │   │   │   ├── s8_taeo_5v_scale_in
│   │   │   │   ├── s8_taeo_mvprth_scale_in
│   │   │   │   ├── s8_taeo_pvprth_scale_in
│   │   │   │   ├── s8_taeo_vprt_scale_in
│   │   │   │   └── s8_v_bias_in
│   │   │   └── s9
│   │   │       ├── integrators
│   │   │       ├── s9_band_centre_in
│   │   │       ├── s9_bandwidth_in
│   │   │       ├── s9_bb1_reference_1_in
│   │   │       ├── s9_bb1_reference_2_in
│   │   │       ├── s9_bb2_reference_1_in
│   │   │       ├── s9_bb2_reference_2_in
│   │   │       ├── s9_bbeu_5vref_in
│   │   │       ├── s9_bbeu_bridge_ref_in
│   │   │       ├── s9_bbeu_ground_in
│   │   │       ├── s9_cal_gain_in
│   │   │       ├── s9_cal_offset_in
│   │   │       ├── s9_dt_bb1_in
│   │   │       ├── s9_dt_bb2_in
│   │   │       ├── s9_fee_offset_in
│   │   │       ├── s9_fee_oversampling_factor_in
│   │   │       ├── s9_radiometric_uncertainty_in
│   │   │       ├── s9_scene_temperature_in
│   │   │       ├── s9_t_bb1_in
│   │   │       ├── s9_t_bb2_in
│   │   │       ├── s9_t_det_coarse_in
│   │   │       ├── s9_t_detector_in
│   │   │       ├── s9_taeo_5v_scale_in
│   │   │       ├── s9_taeo_mvprth_scale_in
│   │   │       ├── s9_taeo_pvprth_scale_in
│   │   │       ├── s9_taeo_vprt_scale_in
│   │   │       └── s9_v_bias_in
│   │   └── ioblique
│   │       ├── f2
│   │       │   ├── f2_band_centre_io
│   │       │   ├── f2_bandwidth_io
│   │       │   ├── f2_bb1_reference_1_io
│   │       │   ├── f2_bb1_reference_2_io
│   │       │   ├── f2_bb2_reference_1_io
│   │       │   ├── f2_bb2_reference_2_io
│   │       │   ├── f2_bbeu_5vref_io
│   │       │   ├── f2_bbeu_bridge_ref_io
│   │       │   ├── f2_bbeu_ground_io
│   │       │   ├── f2_cal_gain_io
│   │       │   ├── f2_cal_offset_io
│   │       │   ├── f2_dt_bb1_io
│   │       │   ├── f2_dt_bb2_io
│   │       │   ├── f2_fee_offset_io
│   │       │   ├── f2_radiometric_uncertainty_io
│   │       │   ├── f2_scene_temperature_io
│   │       │   ├── f2_t_bb1_io
│   │       │   ├── f2_t_bb2_io
│   │       │   ├── f2_t_det_coarse_io
│   │       │   ├── f2_t_detector_io
│   │       │   ├── f2_taeo_5v_scale_io
│   │       │   ├── f2_taeo_mvprth_scale_io
│   │       │   ├── f2_taeo_pvprth_scale_io
│   │       │   ├── f2_taeo_vprt_scale_io
│   │       │   └── integrators
│   │       ├── s7
│   │       │   ├── integrators
│   │       │   ├── s7_band_centre_io
│   │       │   ├── s7_bandwidth_io
│   │       │   ├── s7_bb1_reference_1_io
│   │       │   ├── s7_bb1_reference_2_io
│   │       │   ├── s7_bb2_reference_1_io
│   │       │   ├── s7_bb2_reference_2_io
│   │       │   ├── s7_bbeu_5vref_io
│   │       │   ├── s7_bbeu_bridge_ref_io
│   │       │   ├── s7_bbeu_ground_io
│   │       │   ├── s7_cal_gain_io
│   │       │   ├── s7_cal_offset_io
│   │       │   ├── s7_dt_bb1_io
│   │       │   ├── s7_dt_bb2_io
│   │       │   ├── s7_fee_offset_io
│   │       │   ├── s7_fee_oversampling_factor_io
│   │       │   ├── s7_fee_voltage_reference_io
│   │       │   ├── s7_radiometric_uncertainty_io
│   │       │   ├── s7_scene_temperature_io
│   │       │   ├── s7_t_bb1_io
│   │       │   ├── s7_t_bb2_io
│   │       │   ├── s7_t_det_coarse_io
│   │       │   ├── s7_t_detector_io
│   │       │   ├── s7_taeo_5v_scale_io
│   │       │   ├── s7_taeo_mvprth_scale_io
│   │       │   ├── s7_taeo_pvprth_scale_io
│   │       │   ├── s7_taeo_vprt_scale_io
│   │       │   └── s7_vdg_io
│   │       ├── s8
│   │       │   ├── integrators
│   │       │   ├── s8_band_centre_io
│   │       │   ├── s8_bandwidth_io
│   │       │   ├── s8_bb1_reference_1_io
│   │       │   ├── s8_bb1_reference_2_io
│   │       │   ├── s8_bb2_reference_1_io
│   │       │   ├── s8_bb2_reference_2_io
│   │       │   ├── s8_bbeu_5vref_io
│   │       │   ├── s8_bbeu_bridge_ref_io
│   │       │   ├── s8_bbeu_ground_io
│   │       │   ├── s8_cal_gain_io
│   │       │   ├── s8_cal_offset_io
│   │       │   ├── s8_dt_bb1_io
│   │       │   ├── s8_dt_bb2_io
│   │       │   ├── s8_fee_offset_io
│   │       │   ├── s8_fee_oversampling_factor_io
│   │       │   ├── s8_radiometric_uncertainty_io
│   │       │   ├── s8_scene_temperature_io
│   │       │   ├── s8_t_bb1_io
│   │       │   ├── s8_t_bb2_io
│   │       │   ├── s8_t_det_coarse_io
│   │       │   ├── s8_t_detector_io
│   │       │   ├── s8_taeo_5v_scale_io
│   │       │   ├── s8_taeo_mvprth_scale_io
│   │       │   ├── s8_taeo_pvprth_scale_io
│   │       │   ├── s8_taeo_vprt_scale_io
│   │       │   └── s8_v_bias_io
│   │       └── s9
│   │           ├── integrators
│   │           ├── s9_band_centre_io
│   │           ├── s9_bandwidth_io
│   │           ├── s9_bb1_reference_1_io
│   │           ├── s9_bb1_reference_2_io
│   │           ├── s9_bb2_reference_1_io
│   │           ├── s9_bb2_reference_2_io
│   │           ├── s9_bbeu_5vref_io
│   │           ├── s9_bbeu_bridge_ref_io
│   │           ├── s9_bbeu_ground_io
│   │           ├── s9_cal_gain_io
│   │           ├── s9_cal_offset_io
│   │           ├── s9_dt_bb1_io
│   │           ├── s9_dt_bb2_io
│   │           ├── s9_fee_offset_io
│   │           ├── s9_fee_oversampling_factor_io
│   │           ├── s9_radiometric_uncertainty_io
│   │           ├── s9_scene_temperature_io
│   │           ├── s9_t_bb1_io
│   │           ├── s9_t_bb2_io
│   │           ├── s9_t_det_coarse_io
│   │           ├── s9_t_detector_io
│   │           ├── s9_taeo_5v_scale_io
│   │           ├── s9_taeo_mvprth_scale_io
│   │           ├── s9_taeo_pvprth_scale_io
│   │           ├── s9_taeo_vprt_scale_io
│   │           └── s9_v_bias_io
│   ├── meteorology
│   │   ├── cloud_fraction_tp
│   │   ├── columns
│   │   ├── dew_point_tp
│   │   ├── east_west_stress_tp
│   │   ├── latent_heat_tp
│   │   ├── latitude
│   │   ├── longitude
│   │   ├── north_south_stress_tp
│   │   ├── p_atmos
│   │   ├── rows
│   │   ├── sea_ice_fraction_tp
│   │   ├── sea_surface_temperature_tp
│   │   ├── sensible_heat_tp
│   │   ├── skin_temperature_tp
│   │   ├── snow_albedo_tp
│   │   ├── snow_depth_tp
│   │   ├── soil_wetness_tp
│   │   ├── solar_radiation_tp
│   │   ├── specific_humidity_tp
│   │   ├── surface_pressure_tp
│   │   ├── t_series
│   │   ├── temperature_profile_tp
│   │   ├── temperature_tp
│   │   ├── thermal_radiation_tp
│   │   ├── total_column_ozone_tp
│   │   ├── total_column_water_vapour_tp
│   │   ├── u_wind_tp
│   │   ├── v_wind_tp
│   │   ├── x
│   │   └── y
│   ├── processing
│   │   ├── anadir
│   │   │   ├── detector
│   │   │   ├── orphan
│   │   │   │   ├── detector
│   │   │   │   ├── pixel
│   │   │   │   └── scan
│   │   │   ├── pixel
│   │   │   └── scan
│   │   ├── aoblique
│   │   │   ├── detector
│   │   │   ├── orphan
│   │   │   │   ├── detector
│   │   │   │   ├── pixel
│   │   │   │   └── scan
│   │   │   ├── pixel
│   │   │   └── scan
│   │   ├── bnadir
│   │   │   ├── detector
│   │   │   ├── orphan
│   │   │   │   ├── detector
│   │   │   │   ├── pixel
│   │   │   │   └── scan
│   │   │   ├── pixel
│   │   │   └── scan
│   │   ├── boblique
│   │   │   ├── detector
│   │   │   ├── orphan
│   │   │   │   ├── detector
│   │   │   │   ├── pixel
│   │   │   │   └── scan
│   │   │   ├── pixel
│   │   │   └── scan
│   │   ├── fnadir
│   │   │   ├── detector
│   │   │   ├── orphan
│   │   │   │   ├── detector
│   │   │   │   ├── pixel
│   │   │   │   └── scan
│   │   │   ├── pixel
│   │   │   └── scan
│   │   ├── foblique
│   │   │   ├── detector
│   │   │   ├── orphan
│   │   │   │   ├── detector
│   │   │   │   ├── pixel
│   │   │   │   └── scan
│   │   │   ├── pixel
│   │   │   └── scan
│   │   ├── inadir
│   │   │   ├── detector
│   │   │   ├── orphan
│   │   │   │   ├── detector
│   │   │   │   ├── pixel
│   │   │   │   └── scan
│   │   │   ├── pixel
│   │   │   └── scan
│   │   └── ioblique
│   │       ├── detector
│   │       ├── orphan
│   │       │   ├── detector
│   │       │   ├── pixel
│   │       │   └── scan
│   │       ├── pixel
│   │       └── scan
│   ├── time_an
│   │   ├── nadir_first_scan_a
│   │   ├── nadir_last_scan_a
│   │   ├── nadir_maximal_ts_a
│   │   ├── nadir_minimal_ts_a
│   │   ├── oblique_first_scan_a
│   │   ├── oblique_last_scan_a
│   │   ├── oblique_maximal_ts_a
│   │   └── oblique_minimal_ts_a
│   ├── time_bn
│   │   ├── nadir_first_scan_b
│   │   ├── nadir_last_scan_b
│   │   ├── nadir_maximal_ts_b
│   │   ├── nadir_minimal_ts_b
│   │   ├── oblique_first_scan_b
│   │   ├── oblique_last_scan_b
│   │   ├── oblique_maximal_ts_b
│   │   └── oblique_minimal_ts_b
│   ├── time_in
│   │   ├── nadir_first_scan_i
│   │   ├── nadir_last_scan_i
│   │   ├── nadir_maximal_ts_i
│   │   ├── nadir_minimal_ts_i
│   │   ├── oblique_first_scan_i
│   │   ├── oblique_last_scan_i
│   │   ├── oblique_maximal_ts_i
│   │   └── oblique_minimal_ts_i
│   └── viscal
│       ├── integrators
│       ├── s1_bb1_means
│       ├── s1_bb1_sd
│       ├── s1_slopes
│       ├── s1_solar_irradiances
│       ├── s1_viscal_means
│       ├── s1_viscal_sd
│       ├── s2_bb1_means
│       ├── s2_bb1_sd
│       ├── s2_slopes
│       ├── s2_solar_irradiances
│       ├── s2_viscal_means
│       ├── s2_viscal_sd
│       ├── s3_bb1_means
│       ├── s3_bb1_sd
│       ├── s3_slopes
│       ├── s3_solar_irradiances
│       ├── s3_viscal_means
│       ├── s3_viscal_sd
│       ├── s4_bb1_means
│       ├── s4_bb1_sd
│       ├── s4_slopes
│       ├── s4_solar_irradiances
│       ├── s4_viscal_means
│       ├── s4_viscal_sd
│       ├── s5_bb1_means
│       ├── s5_bb1_sd
│       ├── s5_slopes
│       ├── s5_solar_irradiances
│       ├── s5_viscal_means
│       ├── s5_viscal_sd
│       ├── s6_bb1_means
│       ├── s6_bb1_sd
│       ├── s6_slopes
│       ├── s6_solar_irradiances
│       ├── s6_viscal_means
│       ├── s6_viscal_sd
│       ├── swir_detectors
│       └── visible_detectors
├── measurements 🟣 (C)
│   ├── anadir
│   │   ├── columns
│   │   ├── elevation
│   │   ├── latitude
│   │   ├── longitude
│   │   ├── orphan
│   │   │   ├── columns
│   │   │   ├── elevation_an
│   │   │   ├── latitude_an
│   │   │   ├── longitude_an
│   │   │   ├── rows
│   │   │   ├── s1_radiance
│   │   │   ├── s2_radiance
│   │   │   ├── s3_radiance
│   │   │   ├── s4_radiance
│   │   │   ├── s5_radiance
│   │   │   ├── s6_radiance
│   │   │   ├── x_an
│   │   │   └── y_an
│   │   ├── rows
│   │   ├── s1_radiance_an
│   │   ├── s2_radiance_an
│   │   ├── s3_radiance_an
│   │   ├── s4_radiance_an
│   │   ├── s5_radiance_an
│   │   ├── s6_radiance_an
│   │   ├── time_stamp
│   │   ├── x
│   │   └── y
│   ├── aoblique
│   │   ├── columns
│   │   ├── elevation
│   │   ├── latitude
│   │   ├── longitude
│   │   ├── orphan
│   │   │   ├── columns
│   │   │   ├── elevation_ao
│   │   │   ├── latitude_ao
│   │   │   ├── longitude_ao
│   │   │   ├── rows
│   │   │   ├── s1_radiance
│   │   │   ├── s2_radiance
│   │   │   ├── s3_radiance
│   │   │   ├── s4_radiance
│   │   │   ├── s5_radiance
│   │   │   ├── s6_radiance
│   │   │   ├── x_ao
│   │   │   └── y_ao
│   │   ├── rows
│   │   ├── s1_radiance_ao
│   │   ├── s2_radiance_ao
│   │   ├── s3_radiance_ao
│   │   ├── s4_radiance_ao
│   │   ├── s5_radiance_ao
│   │   ├── s6_radiance_ao
│   │   ├── x
│   │   └── y
│   ├── bnadir
│   │   ├── columns
│   │   ├── elevation
│   │   ├── latitude
│   │   ├── longitude
│   │   ├── orphan
│   │   │   ├── columns
│   │   │   ├── elevation_bn
│   │   │   ├── latitude_bn
│   │   │   ├── longitude_bn
│   │   │   ├── rows
│   │   │   ├── s4_radiance
│   │   │   ├── s5_radiance
│   │   │   ├── s6_radiance
│   │   │   ├── x_bn
│   │   │   └── y_bn
│   │   ├── rows
│   │   ├── s4_radiance_bn
│   │   ├── s5_radiance_bn
│   │   ├── s6_radiance_bn
│   │   ├── time_stamp
│   │   ├── x
│   │   └── y
│   ├── boblique
│   │   ├── columns
│   │   ├── elevation
│   │   ├── latitude
│   │   ├── longitude
│   │   ├── orphan
│   │   │   ├── columns
│   │   │   ├── elevation_bo
│   │   │   ├── latitude_bo
│   │   │   ├── longitude_bo
│   │   │   ├── rows
│   │   │   ├── s4_radiance
│   │   │   ├── s5_radiance
│   │   │   ├── s6_radiance
│   │   │   ├── x_bo
│   │   │   └── y_bo
│   │   ├── rows
│   │   ├── s4_radiance_bo
│   │   ├── s5_radiance_bo
│   │   ├── s6_radiance_bo
│   │   ├── x
│   │   └── y
│   ├── fnadir
│   │   ├── columns
│   │   ├── elevation
│   │   ├── f1_bt_fn
│   │   ├── latitude
│   │   ├── longitude
│   │   ├── orphan
│   │   │   ├── columns
│   │   │   ├── elevation_fn
│   │   │   ├── f1_bt
│   │   │   ├── latitude_fn
│   │   │   ├── longitude_fn
│   │   │   ├── rows
│   │   │   ├── x_fn
│   │   │   └── y_fn
│   │   ├── rows
│   │   ├── x
│   │   └── y
│   ├── foblique
│   │   ├── columns
│   │   ├── elevation
│   │   ├── f1_bt_fo
│   │   ├── latitude
│   │   ├── longitude
│   │   ├── orphan
│   │   │   ├── columns
│   │   │   ├── elevation_fo
│   │   │   ├── f1_bt
│   │   │   ├── latitude_fo
│   │   │   ├── longitude_fo
│   │   │   ├── x_fo
│   │   │   └── y_fo
│   │   ├── x
│   │   └── y
│   ├── inadir
│   │   ├── columns
│   │   ├── elevation
│   │   ├── f2_bt_in
│   │   ├── latitude
│   │   ├── longitude
│   │   ├── orphan
│   │   │   ├── columns
│   │   │   ├── elevation_in
│   │   │   ├── f2_bt
│   │   │   ├── latitude_in
│   │   │   ├── longitude_in
│   │   │   ├── rows
│   │   │   ├── s7_bt
│   │   │   ├── s8_bt
│   │   │   ├── s9_bt
│   │   │   ├── x_in
│   │   │   └── y_in
│   │   ├── rows
│   │   ├── s7_bt_in
│   │   ├── s8_bt_in
│   │   ├── s9_bt_in
│   │   ├── time_stamp
│   │   ├── x
│   │   └── y
│   └── ioblique
│       ├── columns
│       ├── elevation
│       ├── f2_bt_io
│       ├── latitude
│       ├── longitude
│       ├── orphan
│       │   ├── columns
│       │   ├── elevation_io
│       │   ├── f2_bt
│       │   ├── latitude_io
│       │   ├── longitude_io
│       │   ├── rows
│       │   ├── s7_bt
│       │   ├── s8_bt
│       │   ├── s9_bt
│       │   ├── x_io
│       │   └── y_io
│       ├── rows
│       ├── s7_bt_io
│       ├── s8_bt_io
│       ├── s9_bt_io
│       ├── x
│       └── y
└── quality
    ├── anadir
    │   ├── cloud_an
    │   ├── confidence_an
    │   ├── orphan
    │   │   ├── cloud
    │   │   ├── confidence
    │   │   ├── pointing
    │   │   ├── s1_exception
    │   │   ├── s2_exception
    │   │   ├── s3_exception
    │   │   ├── s4_exception
    │   │   ├── s5_exception
    │   │   └── s6_exception
    │   ├── pointing_an
    │   ├── s1_exception_an
    │   ├── s2_exception_an
    │   ├── s3_exception_an
    │   ├── s4_exception_an
    │   ├── s5_exception_an
    │   └── s6_exception_an
    ├── aoblique
    │   ├── cloud_ao
    │   ├── confidence_ao
    │   ├── orphan
    │   │   ├── cloud
    │   │   ├── confidence
    │   │   ├── pointing
    │   │   ├── s1_exception
    │   │   ├── s2_exception
    │   │   ├── s3_exception
    │   │   ├── s4_exception
    │   │   ├── s5_exception
    │   │   └── s6_exception
    │   ├── pointing_ao
    │   ├── s1_exception_ao
    │   ├── s2_exception_ao
    │   ├── s3_exception_ao
    │   ├── s4_exception_ao
    │   ├── s5_exception_ao
    │   └── s6_exception_ao
    ├── bnadir
    │   ├── cloud_bn
    │   ├── confidence_bn
    │   ├── orphan
    │   │   ├── cloud
    │   │   ├── confidence
    │   │   ├── pointing
    │   │   ├── s4_exception
    │   │   ├── s5_exception
    │   │   └── s6_exception
    │   ├── pointing_bn
    │   ├── s4_exception_bn
    │   ├── s5_exception_bn
    │   └── s6_exception_bn
    ├── boblique
    │   ├── cloud_bo
    │   ├── confidence_bo
    │   ├── orphan
    │   │   ├── cloud
    │   │   ├── confidence
    │   │   ├── pointing
    │   │   ├── s4_exception
    │   │   ├── s5_exception
    │   │   └── s6_exception
    │   ├── pointing_bo
    │   ├── s4_exception_bo
    │   ├── s5_exception_bo
    │   └── s6_exception_bo
    ├── fnadir
    │   ├── cloud_fn
    │   ├── confidence_fn
    │   ├── f1_exception_fn
    │   ├── orphan
    │   │   ├── cloud
    │   │   ├── confidence
    │   │   ├── f1_exception
    │   │   └── pointing
    │   └── pointing_fn
    ├── foblique
    │   ├── cloud_fo
    │   ├── confidence_fo
    │   ├── f1_exception_fo
    │   ├── orphan
    │   │   ├── cloud
    │   │   ├── confidence
    │   │   ├── f1_exception
    │   │   └── pointing
    │   └── pointing_fo
    ├── inadir
    │   ├── cloud_in
    │   ├── confidence_in
    │   ├── f2_exception_in
    │   ├── orphan
    │   │   ├── cloud
    │   │   ├── confidence
    │   │   ├── f2_exception
    │   │   ├── pointing
    │   │   ├── s7_exception
    │   │   ├── s8_exception
    │   │   └── s9_exception
    │   ├── pointing_in
    │   ├── s7_exception_in
    │   ├── s8_exception_in
    │   └── s9_exception_in
    └── ioblique
        ├── cloud_io
        ├── confidence_io
        ├── f2_exception_io
        ├── orphan
        │   ├── cloud
        │   ├── confidence
        │   ├── f2_exception
        │   ├── pointing
        │   ├── s7_exception
        │   ├── s8_exception
        │   └── s9_exception
        ├── pointing_io
        ├── s7_exception_io
        ├── s8_exception_io
        └── s9_exception_io
```
</details>

### S3 SLSTR LST
<details>
<summary>S3 SLSTR LST</summary>

```


=== S3A_SL_2_LST____20240915T072403_20240915T072703_20240915T094328_0179_117_049_2340_PS1_O_NR_004.zarr ===
S3A_SL_2_LST____20240915T072403_20240915T072703_20240915T094328_0179_117_049_2340_PS1_O_NR_004.zarr 🔵 (P), 🔴 (S), 🟣 (C)
├── conditions
│   ├── auxiliary
│   │   ├── biome
│   │   ├── elevation
│   │   ├── fraction
│   │   ├── ndvi
│   │   ├── orphan
│   │   │   ├── biome
│   │   │   ├── elevation
│   │   │   ├── fraction
│   │   │   ├── ndvi
│   │   │   └── tcwv
│   │   └── tcwv
│   ├── geometry
│   │   ├── columns
│   │   ├── latitude
│   │   ├── longitude
│   │   ├── rows
│   │   ├── sat_azimuth_tn
│   │   ├── sat_path_tn
│   │   ├── sat_zenith_tn
│   │   ├── solar_azimuth_tn
│   │   ├── solar_path_tn
│   │   ├── solar_zenith_tn
│   │   ├── x
│   │   └── y
│   ├── meteorology
│   │   ├── cloud_fraction_tp
│   │   ├── columns
│   │   ├── dew_point_tp
│   │   ├── east_west_stress_tp
│   │   ├── latent_heat_tp
│   │   ├── latitude
│   │   ├── longitude
│   │   ├── north_south_stress_tp
│   │   ├── p_atmos
│   │   ├── rows
│   │   ├── sea_ice_fraction_tp
│   │   ├── sea_surface_temperature_tp
│   │   ├── sensible_heat_tp
│   │   ├── skin_temperature_tp
│   │   ├── snow_albedo_tp
│   │   ├── snow_depth_tp
│   │   ├── soil_wetness_tp
│   │   ├── solar_radiation_tp
│   │   ├── specific_humidity_tp
│   │   ├── surface_pressure_tp
│   │   ├── t_series
│   │   ├── temperature_profile_tp
│   │   ├── temperature_tp
│   │   ├── thermal_radiation_tp
│   │   ├── total_column_ozone_tp
│   │   ├── total_column_water_vapour_tp
│   │   ├── u_wind_tp
│   │   ├── v_wind_tp
│   │   ├── x
│   │   └── y
│   ├── processing
│   │   ├── detector
│   │   ├── orphan
│   │   │   ├── detector
│   │   │   ├── pixel
│   │   │   └── scan
│   │   ├── pixel
│   │   └── scan
│   └── time
│       ├── nadir_first_scan_i
│       ├── nadir_last_scan_i
│       ├── nadir_maximal_ts_i
│       ├── nadir_minimal_ts_i
│       ├── oblique_first_scan_i
│       ├── oblique_last_scan_i
│       ├── oblique_maximal_ts_i
│       ├── oblique_minimal_ts_i
│       └── time_stamp_i
├── measurements 🟢 (M), 🟣 (C)
│   ├── orphan
│   │   ├── columns
│   │   ├── latitude
│   │   ├── longitude
│   │   ├── lst
│   │   ├── rows
│   │   ├── x
│   │   └── y
│   ├── r0
│   │   ├── columns
│   │   ├── latitude
│   │   ├── longitude
│   │   ├── lst
│   │   ├── rows
│   │   ├── x
│   │   └── y
│   ├── r1
│   │   ├── columns
│   │   ├── latitude
│   │   ├── longitude
│   │   ├── lst
│   │   ├── rows
│   │   ├── x
│   │   └── y
│   └── r2
│       ├── columns
│       ├── latitude
│       ├── longitude
│       ├── lst
│       ├── rows
│       ├── x
│       └── y
└── quality
    ├── cloud_in
    ├── confidence_in
    ├── exception
    ├── lst_uncertainty
    ├── lst_uncertainty_atm
    ├── lst_uncertainty_geo
    ├── lst_uncertainty_random
    ├── lst_uncertainty_sf
    ├── lst_uncertainty_sys
    ├── lst_uncertainty_t
    ├── orphan
    │   ├── cloud_orphan_in
    │   ├── confidence_orphan_in
    │   ├── exception
    │   ├── lst_uncertainty
    │   ├── lst_uncertainty_atm
    │   ├── lst_uncertainty_geo
    │   ├── lst_uncertainty_random
    │   ├── lst_uncertainty_sf
    │   ├── lst_uncertainty_sys
    │   ├── lst_uncertainty_t
    │   └── pointing_orphan_in
    └── pointing_in
```
</details>
