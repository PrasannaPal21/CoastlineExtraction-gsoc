# Testing Guide

This directory contains tests for the coastline extraction project. Tests use pytest.

## Running Tests

### Install test dependencies

```bash
# activate your virtual environment first
venv\Scripts\activate  # Windows
# or: source venv/bin/activate  # Linux/Mac

# install pytest
pip install pytest pytest-cov
```

### Run all tests

```bash
# basic test run
pytest tests/

# with verbose output
pytest tests/ -v

# with coverage report
pytest tests/ --cov=. --cov-report=html
```

### Run specific test file

```bash
pytest tests/test_load_config.py -v
```

### Run a single test

```bash
pytest tests/test_load_config.py::test_load_config_loads_successfully -v
```

## Test Structure

- `conftest.py` - shared fixtures and setup
- `test_*.py` - individual test files for each module
- `fixtures/` - sample data files for testing (coming soon)

## Writing New Tests

When adding new tests:

1. Create a new file named `test_<module_name>.py`
2. Import the functions you want to test
3. Write test functions starting with `test_`
4. Use fixtures from conftest.py for common setup

Example:
```python
def test_my_function():
    result = my_function(input_data)
    assert result == expected_output
```

## Current Test Coverage

- Configuration loading (load_config.py) ✓
- More tests coming soon...

## Notes

- Tests require sample data files to be present
- Some tests might fail if config paths are not set up correctly
- Make sure you're in project root when running tests
