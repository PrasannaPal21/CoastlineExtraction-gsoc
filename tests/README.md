# Testing Guide

This directory contains the test suite for the CoastlineExtraction project.

## Quick Start

```bash
# install test dependencies
pip install pytest pytest-cov

# run all tests
pytest tests/ -v

# run with coverage
pytest tests/ --cov=. --cov-report=term-missing
```

## Test Files

| File | Tests | What it covers |
|------|-------|----------------|
| `test_load_config.py` | 9 | Configuration loading and path helpers |
| `test_check_crs.py` | 9 | CRS detection and matching for rasters/vectors |
| `test_rastertools.py` | 16 | Sliding window, morphological ops, NDWI formula, Otsu threshold |
| `test_spatial_utils.py` | 14 | Spatial overlap detection, geometry operations |
| `test_integration.py` | 10 | End-to-end workflow tests with real sample data |

**Total: 58 tests**

## Running Specific Tests

```bash
# single file
pytest tests/test_load_config.py -v

# single test
pytest tests/test_load_config.py::test_load_config_loads_successfully -v

# tests matching a pattern
pytest tests/ -k "ndwi" -v
```

## Test Structure

```
tests/
├── __init__.py          # package init
├── conftest.py          # shared fixtures
├── test_load_config.py  # config system tests
├── test_check_crs.py    # CRS validation tests
├── test_rastertools.py  # raster processing tests
├── test_spatial_utils.py # spatial utility tests
├── test_integration.py  # end-to-end workflow tests
└── README.md            # this file
```

## Fixtures (conftest.py)

- `temp_dir` - temporary directory, auto-cleaned after test
- `project_root` - path to project root
- `sample_config_path` - path to config template
- `sample_data_dir` - path to sample data
- `mock_config` - fake config dict for testing

## Writing New Tests

1. Create a file named `test_<module>.py`
2. Import what you need to test
3. Write functions starting with `test_`
4. Use fixtures from conftest.py for setup

Example:
```python
def test_my_function(temp_dir):
    result = my_function()
    assert result == expected
```

## Notes

- Some tests create temporary rasters/shapefiles - they're cleaned up automatically
- Integration tests use actual sample data from `sample_data/`
- Tests avoid importing modules with heavy deps (like arosics) by testing algorithm logic directly
