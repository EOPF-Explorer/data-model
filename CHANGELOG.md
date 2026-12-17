# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

### Breaking

* The S2, S1 RTC and Sentinel-3 (OLCI, SLSTR) converters and the shared write path no longer write
  the CF grid mapping of GeoZarr V0: no `spatial_ref` arrays (with `crs_wkt` /
  `spatial_ref` attributes) and no `grid_mapping` attributes. Their only
  georeferencing is the `proj` and `spatial` conventions; an input's grid
  mapping is carried over as `proj:code`. An array opened on its own has no
  CRS; read `proj:code` from its group. Stores written before are still read.
  The generic converter (`create_geozarr_dataset`) still writes the grid
  mapping ([#352](https://github.com/EOPF-Explorer/data-model/issues/352)).
* This breaks CRS resolution in rioxarray as released (0.23 and 0.24): it
  recognizes the proj convention only under the name `"proj:"`, while the proj
  v0.1 spec names it `"proj"`, so `ds.rio.crs` is `None` for this output.

## 0.14.0 (2026-12-15)

## What's Changed
* fix(s1)!: complete the stac_discovery assets for Sentinel-1 SLC and GRD by @shollendEODC in https://github.com/EOPF-Explorer/data-model/pull/367
* feat(s3): Sentinel-3 OLCI conversion on the instrument grid by @shollendEODC in https://github.com/EOPF-Explorer/data-model/pull/374
* deps(deps): bump filelock from 4.2.1 to 4.3.0 by @dependabot[bot] in https://github.com/EOPF-Explorer/data-model/pull/390
* fix(deps)!: support pydantic-zarr 0.12 and remove the pyz wrapper by @d-v-b in https://github.com/EOPF-Explorer/data-model/pull/362
* fix: center overview x/y coordinates on pixels by @chenyangsu in https://github.com/EOPF-Explorer/data-model/pull/382
* fix: refactor for `chunk_and_shard_coords` in utils and triggering for all optimized product pipelines by @shollendEODC in https://github.com/EOPF-Explorer/data-model/pull/388
* ci(dependabot): stop proposing pydantic-zarr minor updates by @d-v-b in https://github.com/EOPF-Explorer/data-model/pull/394
* feat(s3)!: Sentinel-3 SLSTR (RBT, LST) conversion and one Sentinel-3 pipeline by @shollendEODC in https://github.com/EOPF-Explorer/data-model/pull/385
* fix(s2): keep the SCL flag attributes of the source product by @shollendEODC in https://github.com/EOPF-Explorer/data-model/pull/389
* ci(deps): bump the actions group across 1 directory with 2 updates by @dependabot[bot] in https://github.com/EOPF-Explorer/data-model/pull/391

## New Contributors
* @chenyangsu made their first contribution in https://github.com/EOPF-Explorer/data-model/pull/382

**Full Changelog**: https://github.com/EOPF-Explorer/data-model/compare/v0.13.2...v0.14.0

## 0.13.2 (2026-11-30)

## What's Changed
* deps(deps): bump soupsieve from 2.9.2 to 4.0 in the uv-security group across 1 directory by @dependabot[bot] in https://github.com/EOPF-Explorer/data-model/pull/358
* fix(deps): raise tornado floor to 6.6.1 by @lhoupert in https://github.com/EOPF-Explorer/data-model/pull/369
* ci: stop grouping Dependabot security updates and audit main weekly by @lhoupert in https://github.com/EOPF-Explorer/data-model/pull/371
* fix(deps): raise setuptools floor to 84.1.0 by @lhoupert in https://github.com/EOPF-Explorer/data-model/pull/377
* ci(deps): bump the actions group with 2 updates by @dependabot[bot] in https://github.com/EOPF-Explorer/data-model/pull/375
* refactor(data-api): remove the CF standard-name check and its import-time download by @lhoupert in https://github.com/EOPF-Explorer/data-model/pull/285
* fix: keep the fill value for products with non-zero nodata by @shollendEODC in https://github.com/EOPF-Explorer/data-model/pull/363
* fix: do not shard arrays that fit in one chunk by @shollendEODC in https://github.com/EOPF-Explorer/data-model/pull/370
* fix(deps): restrict pydantic-zarr version to <0.12 due to API changes by @emmanuelmathot in https://github.com/EOPF-Explorer/data-model/pull/379


**Full Changelog**: https://github.com/EOPF-Explorer/data-model/compare/v0.13.1...v0.13.2

## 0.13.1 (2026-11-10)

## What's Changed
* fix: limited band statistics to multiscales and measurement arrays by @claxn in https://github.com/EOPF-Explorer/data-model/pull/344
* fix: geometry handling in multiscale creation by @emmanuelmathot in https://github.com/EOPF-Explorer/data-model/pull/347
* deps(deps-dev): update mkdocs-material[imaging] requirement from >=9.1.0 to >=9.8.0 by @dependabot[bot] in https://github.com/EOPF-Explorer/data-model/pull/339


**Full Changelog**: https://github.com/EOPF-Explorer/data-model/compare/v0.13.0...v0.13.1

## 0.13.0 (2026-11-04)

## What's Changed
* revert: undo #281 work pushed to main by mistake by @emmanuelmathot in https://github.com/EOPF-Explorer/data-model/pull/286
* ci: publish release-please releases to PyPI by @emmanuelmathot in https://github.com/EOPF-Explorer/data-model/pull/290
* feat!: one scale/offset encoding switch by @emmanuelmathot in https://github.com/EOPF-Explorer/data-model/pull/287
* Enhance documentation for STAC integration and Zarr asset access by @emmanuelmathot in https://github.com/EOPF-Explorer/data-model/pull/130
* Integrate/cpm geozarr main feat generic conversion s1slc by @shollendEODC in https://github.com/EOPF-Explorer/data-model/pull/292
* chore(deps): group pending Dependabot updates by @lhoupert in https://github.com/EOPF-Explorer/data-model/pull/308
* Removing band injection metadata and aligning with Sentinel PSD in docstrings by @shollendEODC in https://github.com/EOPF-Explorer/data-model/pull/311
* ci(deps): bump the actions group across 1 directory with 4 updates by @dependabot[bot] in https://github.com/EOPF-Explorer/data-model/pull/317
* Adding EOPF-GEOZARR flag to all 'stac_discovery/processing:software' attributes by @shollendEODC in https://github.com/EOPF-Explorer/data-model/pull/310
* fix(olci): write spatial:shape per level and consolidate measurements by @lhoupert in https://github.com/EOPF-Explorer/data-model/pull/306
* deps(deps): bump the uv-security group across 1 directory with 6 updates by @dependabot[bot] in https://github.com/EOPF-Explorer/data-model/pull/321
* deps(deps): bump the uv-security group across 1 directory with 3 updates by @dependabot[bot] in https://github.com/EOPF-Explorer/data-model/pull/323
* feat: addition of multiscale pyramids for cloud/snow probability and classification layers (supersedes #313) by @claxn in https://github.com/EOPF-Explorer/data-model/pull/318
* docs: present eopf-geozarr as the GeoZarr driver for EOPF CPM by @lhoupert in https://github.com/EOPF-Explorer/data-model/pull/322
* deps(deps): bump the uv-minor-patch group across 1 directory with 7 updates by @dependabot[bot] in https://github.com/EOPF-Explorer/data-model/pull/327
* ci(deps): bump the actions group across 1 directory with 4 updates by @dependabot[bot] in https://github.com/EOPF-Explorer/data-model/pull/329
* refactor!: Adding refactoring and harmonization of root consolidation (supersedes #314) by @claxn in https://github.com/EOPF-Explorer/data-model/pull/328
* fix: consistent spatial chunking for Sentinel-2 multiscales by @claxn in https://github.com/EOPF-Explorer/data-model/pull/331
* Enhance GeoZarr mini spec with consolidated metadata details by @emmanuelmathot in https://github.com/EOPF-Explorer/data-model/pull/335
* feat: STAC band statistics by @claxn in https://github.com/EOPF-Explorer/data-model/pull/333
* deps(deps): update dask[array,distributed] requirement from >=2026.1.0 to >=2026.8.0 by @dependabot[bot] in https://github.com/EOPF-Explorer/data-model/pull/341
* deps(deps-dev): update bandit[toml] requirement from >=1.7.0 to >=1.9.4 by @dependabot[bot] in https://github.com/EOPF-Explorer/data-model/pull/340
* deps(deps): bump the uv-minor-patch group with 2 updates by @dependabot[bot] in https://github.com/EOPF-Explorer/data-model/pull/338
* ci(deps): bump the actions group with 2 updates by @dependabot[bot] in https://github.com/EOPF-Explorer/data-model/pull/337
* feat: added `atmosphere` as a new multiscale layer by @claxn in https://github.com/EOPF-Explorer/data-model/pull/343

## New Contributors
* @claxn made their first contribution in https://github.com/EOPF-Explorer/data-model/pull/318

**Full Changelog**: https://github.com/EOPF-Explorer/data-model/compare/v0.12.0...v0.13.0

## 0.12.0 (2026-09-28)

## What's Changed
* feat!: reintegrate cpm-geozarr into main by @emmanuelmathot in https://github.com/EOPF-Explorer/data-model/pull/277


**Full Changelog**: https://github.com/EOPF-Explorer/data-model/compare/v0.11.1...v0.12.0

## 0.11.1 (2026-09-28)

## What's Changed
* fix(s2): compute spatial:bbox and spatial:transform from pixel edges by @emmanuelmathot in https://github.com/EOPF-Explorer/data-model/pull/275
* fix(s1): check out-of-order appends against the latest time slice by @lhoupert in https://github.com/EOPF-Explorer/data-model/pull/279
* fix(deps): bump zarr-cm to 0.5.0 for correct proj/spatial convention metadata by @emmanuelmathot in https://github.com/EOPF-Explorer/data-model/pull/280


**Full Changelog**: https://github.com/EOPF-Explorer/data-model/compare/v0.11.0...v0.11.1

## 0.11.0 (2026-09-18)

## What's Changed
* fix(docs): update documentation to reflect GeoZarr conventions by @emmanuelmathot in https://github.com/EOPF-Explorer/data-model/pull/230
* feat: Sentinel-3 OLCI GeoZarr export by @d-v-b in https://github.com/EOPF-Explorer/data-model/pull/212
* feat: GeoZarr minispec validator, compliant converter output, and doc fixes - #7 by @d-v-b in https://github.com/EOPF-Explorer/data-model/pull/237
* deps: bump Python dependencies and pinned GitHub Actions by @lhoupert in https://github.com/EOPF-Explorer/data-model/pull/264
* feat(s1): Sentinel-1 GRD RTC GeoZarr ingestion, data model and STAC builders by @lhoupert in https://github.com/EOPF-Explorer/data-model/pull/216
* deps(deps): update zarr[cast-value-rs] requirement from <3.3.0,>=3.2.0 to >=3.2.0,<3.4.0 by @dependabot[bot] in https://github.com/EOPF-Explorer/data-model/pull/269
* ci(deps): bump astral-sh/setup-uv from 9.0.0 to 10.0.1 in the actions group by @dependabot[bot] in https://github.com/EOPF-Explorer/data-model/pull/268


**Full Changelog**: https://github.com/EOPF-Explorer/data-model/compare/v0.10.2...v0.11.0

## 0.10.2 (2026-07-17)

## What's Changed
* ci(deps): bump the actions group with 3 updates by @dependabot[bot] in https://github.com/EOPF-Explorer/data-model/pull/185
* bump zarr conventions; migrate type checking to pyright by @d-v-b in https://github.com/EOPF-Explorer/data-model/pull/199
* fix(conversion): concurrent-safe source opening (native-chunk-aligned reads + atomic CacheStore) for data-pipeline#339 by @lhoupert in https://github.com/EOPF-Explorer/data-model/pull/220


**Full Changelog**: https://github.com/EOPF-Explorer/data-model/compare/v0.10.1...v0.10.2

## 0.10.1 (2026-06-09)

## What's Changed
* enh: deprecate v0, fix fill values and sanitize attributes by @emmanuelmathot in https://github.com/EOPF-Explorer/data-model/pull/172
* ci(deps): bump the actions group across 1 directory with 8 updates by @dependabot[bot] in https://github.com/EOPF-Explorer/data-model/pull/167
* deps(deps-dev): bump mypy from 1.20.2 to 2.1.0 by @dependabot[bot] in https://github.com/EOPF-Explorer/data-model/pull/170
* deps(deps): bump the uv-minor-patch group across 1 directory with 4 updates by @dependabot[bot] in https://github.com/EOPF-Explorer/data-model/pull/174
* fix(deps): bump aiohttp to >=3.14.0 to resolve security CVEs by @lhoupert in https://github.com/EOPF-Explorer/data-model/pull/182


**Full Changelog**: https://github.com/EOPF-Explorer/data-model/compare/v0.10.0...v0.10.1

## 0.10.0 (2026-05-12)

## What's Changed
* fix: upgrade pytest to 9.0.3 (CVE-2025-71176) by @lhoupert in https://github.com/EOPF-Explorer/data-model/pull/161
* feat: add store-root spatial:bbox and tighten minispec requirements by @emmanuelmathot in https://github.com/EOPF-Explorer/data-model/pull/164
* feat: implement scale-offset and data type casting via codecs by @d-v-b in https://github.com/EOPF-Explorer/data-model/pull/154
* chore: bump urllib3 to 2.7.0 by @d-v-b in https://github.com/EOPF-Explorer/data-model/pull/166
* chore: skip quicklook groups by @d-v-b in https://github.com/EOPF-Explorer/data-model/pull/165
* chore: group dependabot updates for actions and pip by @lhoupert in https://github.com/EOPF-Explorer/data-model/pull/160
* fix: derive coarse spatial transforms from coordinates by @emmanuelmathot in https://github.com/EOPF-Explorer/data-model/pull/168


**Full Changelog**: https://github.com/EOPF-Explorer/data-model/compare/v0.9.0...v0.10.0

## 0.9.0 (2026-04-02)

## What's Changed
* Add site_url to the mkdocs config by @maxrjones in https://github.com/EOPF-Explorer/data-model/pull/121
* Update GeoZarr mini-spec to EOPF V1 by @emmanuelmathot in https://github.com/EOPF-Explorer/data-model/pull/129
* use zarr-cm for defining zarr conventions metadata by @d-v-b in https://github.com/EOPF-Explorer/data-model/pull/131
* chore/fill value consistency by @d-v-b in https://github.com/EOPF-Explorer/data-model/pull/135
* Set the minimum supported python version to 3.12 by @d-v-b in https://github.com/EOPF-Explorer/data-model/pull/141
* add titiler integration test by @d-v-b in https://github.com/EOPF-Explorer/data-model/pull/137
* Pin GitHub Actions to commit SHAs (coordination#239) by @lhoupert in https://github.com/EOPF-Explorer/data-model/pull/143
* ci: add permissions block and make security checks blocking by @lhoupert in https://github.com/EOPF-Explorer/data-model/pull/145
* enh: clarify CF metadata scope in GeoZarr mini-spec and update attribute definitions by @emmanuelmathot in https://github.com/EOPF-Explorer/data-model/pull/133
* feat: include b08 in resolution groups by @d-v-b in https://github.com/EOPF-Explorer/data-model/pull/152

## New Contributors
* @maxrjones made their first contribution in https://github.com/EOPF-Explorer/data-model/pull/121
* @lhoupert made their first contribution in https://github.com/EOPF-Explorer/data-model/pull/143

**Full Changelog**: https://github.com/EOPF-Explorer/data-model/compare/v0.8.0...v0.9.0

## 0.8.0 (2026-01-21)

## What's Changed
* Add zarr convention declarations to geo and spatial metadata by @emmanuelmathot in https://github.com/EOPF-Explorer/data-model/pull/113
* fix: sentinel-2 multiscales translation, scale values, and spatial bbox consistency by @emmanuelmathot in https://github.com/EOPF-Explorer/data-model/pull/117
* Fix JSON compliance for NaN values in zarr attributes by @emmanuelmathot in https://github.com/EOPF-Explorer/data-model/pull/118
* feat: configure release automation by @emmanuelmathot in https://github.com/EOPF-Explorer/data-model/pull/119


**Full Changelog**: https://github.com/EOPF-Explorer/data-model/compare/v0.7.1...v0.8.0

## [Unreleased]

## [0.7.0] - 2026-01-13

### Changed

- Simplified multiscale generation logic and improved data type handling by converting float64 outputs to float32 (#110)
- Enhanced multiscale processing to use zarr groups instead of file paths for improved I/O efficiency (#110)
- Consolidated test data structure by moving all test examples under unified `_test_data` directory (#105)
- Refined scale offset encoding behavior during multiscale data generation (#110)

### Fixed

- Fixed failing mock tests in multiscale generation pipeline (#110)
- Improved test fixture organization and removed redundant test data files (#105)

## [0.6.1] - 2026-01-05

### Added

- Distributed job monitoring with proper Future status tracking when distributed client is available (#103)
- Post-write verification to catch silent write failures and invalid output datasets

### Changed

- Improved `stream_write_dataset` to use `client.compute()` for better status monitoring when distributed client is active
- Enhanced error reporting with specific failure context and dataset path information
- Added fallback mechanisms for distributed features when client is unavailable

### Fixed

- Fixed issue where CLI would not exit with error code when write operations failed silently

## [0.6.0] - 2025-12-18

### Added

- Spatial Zarr Convention models and metadata support (#100)

### Changed

- Updated multiscales metadata handling for improved compatibility
- Set up VCS versioning based on git tags for automatic version management
- Improved linting configuration by dropping isort and black in favor of stronger linting

### Fixed

- Prevented crash in quality-mask downsampling for Sentinel-2 processing
- Fixed S3 path test issues
- Improved runtime imports for better performance

## [0.3.0] - 2025-11-04

### Added

- `eopf_geozarr.s2_optimization` module with streaming multiscale generation, CLI commands, and validation for Sentinel-2 L2A.
- End-to-end sharding support spanning CLI flags, conversion helpers, Dask execution, and encoding metadata.
- Geo Projection attribute extension documentation plus schema to lock GeoZarr metadata expectations.

### Changed

- Tightened spatial chunk and shard defaults to cut write overhead on large scenes.
- Relocated the entire test suite under `src/eopf_geozarr/tests` and broadened type coverage for tooling.
- Smoothed multiscale metadata handling during streaming writes to keep Sentinel datasets consistent.

### Fixed

- Preserved coordinate dtypes in overview levels and stopped auxiliary coordinate write failures.
- Prevented streaming metadata consolidation from overwriting existing groups between runs.

## [0.2.0] - 2025-09-22

### Added

- Sentinel-1 GRD integration tests and CLI wiring to enforce GeoZarr compliance end to end.
- Reprojection utilities with GCP selection and grid-mapping output for Sentinel-1 converts.

### Changed

- Extended `create_geozarr_dataset` to understand VV/VH polarization groups and build GCP-backed overviews.
- Tuned chunk-size calculation and encoding helpers so shard dimensions and auxiliaries align.

### Fixed

- Stopped auxiliary coordinate writes from failing in overviews when chunked.
- Silenced noisy CLI warnings and aligned launch configs with the packaged tests.

## [0.1.0] - 2025-01-25

### Added

- Initial release of EOPF GeoZarr library
- Core conversion functionality from EOPF datasets to GeoZarr-spec 0.4 compliant format
- Command-line interface with `convert`, `info`, and `validate` commands
- GeoZarr specification compliance features:
  - `_ARRAY_DIMENSIONS` attributes on all arrays
  - CF standard names for all variables
  - `grid_mapping` attributes referencing CF grid_mapping variables
  - `GeoTransform` attributes in grid_mapping variables
  - Proper multiscales metadata structure
- Native CRS preservation (no reprojection to TMS required)
- Multiscale support with COG-style /2 downsampling logic
- Utility functions for data processing:
  - `downsample_2d_array` for block averaging and subsampling
  - `calculate_aligned_chunk_size` for optimal chunking
  - `calculate_overview_levels` for multiscale generation
  - `validate_existing_band_data` for data validation
- Comprehensive test suite with 11 test cases
- Documentation structure with API reference
- Apache 2.0 license
- PyPI package configuration with proper dependencies

### Features

- **Conversion Module**: Core tools for EOPF to GeoZarr transformation
  - `create_geozarr_dataset`: Main conversion function
  - `setup_datatree_metadata_geozarr_spec_compliant`: Metadata setup for GeoZarr compliance
  - `recursive_copy`: Efficient data copying with retry logic
  - `consolidate_metadata`: Zarr metadata consolidation
- **Data API Module**: Foundation for future pydantic-zarr integration
- **CLI Module**: User-friendly command-line interface
- **Utility Functions**: Helper functions for data processing and validation

### Technical Details

- Built on xarray, zarr, and rioxarray
- Supports Python 3.11+
- Follows CF conventions for geospatial metadata
- Implements GeoZarr specification 0.4
- Includes comprehensive error handling and retry logic
- Band-by-band processing for memory efficiency

### Dependencies

- xarray >= 2025.7.1
- zarr >= 3.0.10
- rioxarray >= 0.13.0
- numpy >= 2.3.1
- dask[array,distributed] >= 2025.5.1
- pydantic-zarr (from git)
- cf-xarray >= 0.8.0
- aiohttp >= 3.8.1

### Development

- Pre-commit hooks for code quality
- Black, isort, flake8, and mypy for code formatting and linting
- Pytest for testing with coverage reporting
- Comprehensive CI/CD setup ready
