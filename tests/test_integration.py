"""
Integration tests for the coastline extraction pipeline.

These tests check that different parts of the system work together,
not just in isolation.
"""

import pytest
import os
import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_bounds
import geopandas as gpd
from shapely.geometry import Point

from load_config import load_config, get_image_path, get_shapefile_path
from utils.check_crs import check_crs, crs_match


class TestConfigToPathIntegration:
    """Test that config loading connects to actual file access"""
    
    def test_config_points_to_existing_files(self, sample_config_path):
        """Config should reference files that exist"""
        config = load_config(sample_config_path)
        
        # try to get first image path
        img_path = get_image_path(config, 0)
        
        # the sample image should exist
        assert os.path.exists(img_path), f"Image not found: {img_path}"
        
    def test_config_images_are_valid_rasters(self, sample_config_path):
        """Images in config should be readable rasters"""
        config = load_config(sample_config_path)
        img_path = get_image_path(config, 0)
        
        # try opening with rasterio
        with rasterio.open(img_path) as src:
            assert src.count >= 2  # at least 2 bands for NDWI
            assert src.width > 0
            assert src.height > 0


class TestCRSWorkflow:
    """Test the CRS checking workflow"""
    
    def test_sample_data_has_crs(self, sample_config_path):
        """Sample data should have valid CRS"""
        config = load_config(sample_config_path)
        img_path = get_image_path(config, 0)
        
        crs = check_crs(img_path, verbose=False)
        assert crs is not None
        
    def test_crs_is_projected(self, sample_config_path):
        """Sample imagery should use projected CRS (UTM)"""
        config = load_config(sample_config_path)
        img_path = get_image_path(config, 0)
        
        crs = check_crs(img_path, verbose=False)
        
        # UTM is projected, WGS84 is geographic
        # projected CRS should have is_projected = True
        assert crs.is_projected


class TestNDWIWorkflow:
    """Test the complete NDWI calculation workflow"""
    
    def test_can_read_bands_for_ndwi(self, sample_config_path):
        """Should be able to read green and NIR bands"""
        config = load_config(sample_config_path)
        img_path = get_image_path(config, 0)
        
        with rasterio.open(img_path) as src:
            green = src.read(2).astype(np.float32)  # band 2 = green
            nir = src.read(src.count).astype(np.float32)  # last band = NIR
            
            assert green.shape == nir.shape
            assert green.size > 0
            
    def test_ndwi_calculation_on_real_data(self, sample_config_path):
        """Calculate NDWI on actual sample data"""
        config = load_config(sample_config_path)
        img_path = get_image_path(config, 0)
        
        with rasterio.open(img_path) as src:
            green = src.read(2).astype(np.float32)
            nir = src.read(src.count).astype(np.float32)
            
            np.seterr(divide='ignore', invalid='ignore')
            ndwi = (green - nir) / (green + nir)
            ndwi[np.isnan(ndwi)] = 0
            
            # NDWI should be in valid range
            assert np.nanmin(ndwi) >= -1
            assert np.nanmax(ndwi) <= 1
            
            # should have some variation (not all same value)
            assert np.std(ndwi) > 0.01


class TestFileCreation:
    """Test that output files get created properly"""
    
    def test_can_create_temp_raster(self, temp_dir):
        """Test we can write a raster file"""
        out_path = os.path.join(temp_dir, 'test_output.tif')
        
        data = np.random.rand(100, 100).astype(np.float32)
        transform = from_bounds(0, 0, 100, 100, 100, 100)
        
        with rasterio.open(
            out_path, 'w',
            driver='GTiff',
            height=100, width=100,
            count=1, dtype=data.dtype,
            crs=CRS.from_epsg(32603),
            transform=transform
        ) as dst:
            dst.write(data, 1)
            
        assert os.path.exists(out_path)
        
        # verify it's readable
        with rasterio.open(out_path) as src:
            read_data = src.read(1)
            assert read_data.shape == (100, 100)
            
    def test_can_create_temp_shapefile(self, temp_dir):
        """Test we can write a shapefile"""
        out_path = os.path.join(temp_dir, 'test_points.shp')
        
        points = [Point(0, 0), Point(10, 10)]
        gdf = gpd.GeoDataFrame(geometry=points, crs="EPSG:32603")
        gdf.to_file(out_path)
        
        assert os.path.exists(out_path)
        
        # verify it's readable
        read_gdf = gpd.read_file(out_path)
        assert len(read_gdf) == 2


class TestDataConsistency:
    """Test that data stays consistent through pipeline"""
    
    def test_raster_metadata_preserved(self, temp_dir):
        """CRS and transform should be preserved when copying"""
        original_crs = CRS.from_epsg(32603)
        original_transform = from_bounds(100, 200, 300, 400, 50, 50)
        
        # create original
        orig_path = os.path.join(temp_dir, 'original.tif')
        data = np.ones((50, 50), dtype=np.float32)
        
        with rasterio.open(
            orig_path, 'w',
            driver='GTiff',
            height=50, width=50,
            count=1, dtype=data.dtype,
            crs=original_crs,
            transform=original_transform
        ) as dst:
            dst.write(data, 1)
            
        # read it back
        with rasterio.open(orig_path) as src:
            assert src.crs == original_crs
            assert src.transform == original_transform
            
    def test_shapefile_crs_preserved(self, temp_dir):
        """CRS should be preserved when saving/loading shapefile"""
        original_crs = "EPSG:32603"
        
        path = os.path.join(temp_dir, 'test.shp')
        points = [Point(50, 50)]
        gdf = gpd.GeoDataFrame(geometry=points, crs=original_crs)
        gdf.to_file(path)
        
        read_gdf = gpd.read_file(path)
        
        # CRS should match
        assert read_gdf.crs.to_epsg() == 32603
