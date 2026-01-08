"""
Test configuration and fixtures for coastline extraction tests.

This file sets up pytest fixtures that can be used across multiple test files.
"""

import pytest
import os
import tempfile
import shutil
from pathlib import Path


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files."""
    tmpdir = tempfile.mkdtemp()
    yield tmpdir
    # cleanup after test
    shutil.rmtree(tmpdir)


@pytest.fixture
def project_root():
    """Get project root directory for accessing test data."""
    # go up from tests/ to project root
    return Path(__file__).parent.parent


@pytest.fixture
def sample_config_path(project_root):
    """Path to the config template file."""
    return os.path.join(project_root, 'config_template.json')


@pytest.fixture
def sample_data_dir(project_root):
    """Path to sample data directory."""
    return os.path.join(project_root, 'sample_data')


# fixture for loading config without errors
@pytest.fixture
def mock_config():
    """Returns a basic config dict for testing."""
    return {
        "image_folder": "sample_data/PlanetLabs",
        "image_files": ["test_image.tif"],
        "shapefile_folder": "USGS_Coastlines",
        "shapefiles": ["test_points.shp"],
        "ground_truth_folder": "ground_truth",
        "ground_truth_files": ["test_coastline.shp"]
    }
