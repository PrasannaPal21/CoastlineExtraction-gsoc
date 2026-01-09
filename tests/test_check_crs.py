"""
Tests for CRS (Coordinate Reference System) validation utilities.

Testing the check_crs module to make sure CRS checking works properly
for both raster and vector files.
"""

import pytest
import os
import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_bounds
import geopandas as gpd
from shapely.geometry import Point

from utils.check_crs import check_crs, crs_match


@pytest.fixture
def sample_raster_utm(temp_dir):
    """Create a small test raster with UTM Zone 3N CRS."""
    filepath = os.path.join(temp_dir, 'test_utm.tif')
    
    # make a tiny 10x10 raster
    data = np.ones((10, 10), dtype=np.uint8)
    
    # UTM Zone 3N - same as the project uses
    crs = CRS.from_epsg(32603)
    transform = from_bounds(0, 0, 10, 10, 10, 10)
    
    with rasterio.open(
        filepath, 'w',
        driver='GTiff',
        height=10, width=10,
        count=1, dtype=data.dtype,
        crs=crs, transform=transform
    ) as dst:
        dst.write(data, 1)
    
    return filepath


@pytest.fixture  
def sample_raster_wgs84(temp_dir):
    """Create a test raster with WGS84 CRS."""
    filepath = os.path.join(temp_dir, 'test_wgs84.tif')
    
    data = np.ones((10, 10), dtype=np.uint8)
    crs = CRS.from_epsg(4326)  # WGS 84
    transform = from_bounds(-180, -90, 180, 90, 10, 10)
    
    with rasterio.open(
        filepath, 'w',
        driver='GTiff',
        height=10, width=10,
        count=1, dtype=data.dtype,
        crs=crs, transform=transform
    ) as dst:
        dst.write(data, 1)
    
    return filepath


@pytest.fixture
def sample_shapefile_utm(temp_dir):
    """Create a simple shapefile with UTM CRS."""
    filepath = os.path.join(temp_dir, 'test_points.shp')
    
    # just a couple test points
    points = [Point(0, 0), Point(1, 1)]
    gdf = gpd.GeoDataFrame(geometry=points, crs="EPSG:32603")
    gdf.to_file(filepath)
    
    return filepath


def test_check_crs_returns_crs_for_raster(sample_raster_utm):
    """Test that check_crs returns a CRS object for raster files."""
    crs = check_crs(sample_raster_utm, verbose=False)
    
    assert crs is not None
    assert crs.to_epsg() == 32603


def test_check_crs_returns_crs_for_shapefile(sample_shapefile_utm):
    """Test CRS detection works for shapefiles."""
    crs = check_crs(sample_shapefile_utm, verbose=False)
    
    assert crs is not None
    # geopandas might return the CRS in different format
    # just check it's valid
    assert 'utm' in str(crs).lower() or '32603' in str(crs)


def test_check_crs_returns_none_for_missing_file():
    """Should return None if file doesn't exist."""
    crs = check_crs('nonexistent_file.tif', verbose=False)
    assert crs is None


def test_check_crs_returns_none_for_unsupported_type(temp_dir):
    """Unsupported file types should return None."""
    txt_file = os.path.join(temp_dir, 'test.txt')
    with open(txt_file, 'w') as f:
        f.write('not a geospatial file')
    
    crs = check_crs(txt_file, verbose=False)
    assert crs is None


def test_crs_match_returns_true_for_same_crs(sample_raster_utm, sample_shapefile_utm):
    """Two files with same CRS should match."""
    result = crs_match(sample_raster_utm, sample_shapefile_utm, verbose=False)
    assert result is True


def test_crs_match_returns_false_for_different_crs(sample_raster_utm, sample_raster_wgs84):
    """Files with different CRS should not match."""
    result = crs_match(sample_raster_utm, sample_raster_wgs84, verbose=False)
    assert result is False


def test_crs_match_returns_false_when_file_missing(sample_raster_utm):
    """Should return False if one file doesn't exist."""
    result = crs_match(sample_raster_utm, 'missing_file.tif', verbose=False)
    assert result is False


def test_check_crs_verbose_mode_prints(sample_raster_utm, capsys):
    """Verbose mode should print CRS info."""
    check_crs(sample_raster_utm, verbose=True)
    
    captured = capsys.readouterr()
    # should have printed something about the file
    assert 'test_utm.tif' in captured.out
    assert 'CRS' in captured.out


def test_different_file_types_can_match(sample_raster_utm, sample_shapefile_utm):
    """Raster and vector files should be able to match CRS."""
    # both are UTM Zone 3N
    result = crs_match(sample_raster_utm, sample_shapefile_utm, verbose=False)
    assert result is True
