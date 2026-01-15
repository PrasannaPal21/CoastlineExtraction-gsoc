"""
Tests for spatial analysis and GIS utility functions.
"""

import pytest
import numpy as np
import geopandas as gpd
from shapely.geometry import Point, LineString, Polygon, MultiPoint
import os

from utils.spatial_analysis import log_spatial_info


class TestLogSpatialInfo:
    """Tests for the spatial info logging function"""
    
    @pytest.fixture
    def mock_raster_bounds(self):
        """Create fake raster bounds like rasterio returns"""
        class Bounds:
            left = 0
            bottom = 0
            right = 100
            top = 100
        return Bounds()
    
    @pytest.fixture
    def points_inside(self):
        """Points that are inside the raster bounds"""
        points = [Point(50, 50), Point(60, 60)]
        return gpd.GeoSeries(points)
    
    @pytest.fixture
    def points_outside(self):
        """Points completely outside the raster"""
        points = [Point(200, 200), Point(300, 300)]
        return gpd.GeoSeries(points)
    
    def test_logs_without_error(self, mock_raster_bounds, points_inside, capsys):
        """Should not crash when given valid inputs"""
        # just checking it doesn't throw
        log_spatial_info(mock_raster_bounds, points_inside)
        
        captured = capsys.readouterr()
        assert "Spatial Information" in captured.out
        
    def test_shows_raster_bounds(self, mock_raster_bounds, points_inside, capsys):
        """Should print the raster bounds"""
        log_spatial_info(mock_raster_bounds, points_inside)
        
        captured = capsys.readouterr()
        assert "Raster bounds" in captured.out
        
    def test_shows_overlap_when_inside(self, mock_raster_bounds, points_inside, capsys):
        """Should show overlap area when points are inside"""
        log_spatial_info(mock_raster_bounds, points_inside)
        
        captured = capsys.readouterr()
        assert "Overlap area" in captured.out
        
    def test_warns_no_overlap(self, mock_raster_bounds, points_outside, capsys):
        """Should warn if points don't overlap with raster"""
        log_spatial_info(mock_raster_bounds, points_outside)
        
        captured = capsys.readouterr()
        assert "WARNING" in captured.out or "No spatial overlap" in captured.out.lower()
        
    def test_handles_empty_points(self, mock_raster_bounds, capsys):
        """Should handle empty geometry"""
        empty_points = gpd.GeoSeries([])
        log_spatial_info(mock_raster_bounds, empty_points)
        
        captured = capsys.readouterr()
        assert "WARNING" in captured.out


# testing overlap calculation logic directly
class TestOverlapCalculation:
    """Tests for the bounding box overlap logic"""
    
    def test_full_overlap(self):
        # box1: 0-100, box2: 25-75 (fully inside)
        box1 = (0, 0, 100, 100)  # left, bottom, right, top
        box2 = (25, 25, 75, 75)
        
        overlap_left = max(box1[0], box2[0])
        overlap_bottom = max(box1[1], box2[1])
        overlap_right = min(box1[2], box2[2])
        overlap_top = min(box1[3], box2[3])
        
        assert overlap_right > overlap_left  # has overlap
        assert overlap_top > overlap_bottom
        
    def test_no_overlap(self):
        # two boxes that don't touch
        box1 = (0, 0, 50, 50)
        box2 = (100, 100, 200, 200)
        
        overlap_left = max(box1[0], box2[0])
        overlap_right = min(box1[2], box2[2])
        
        assert overlap_right <= overlap_left  # no horizontal overlap
        
    def test_partial_overlap(self):
        # boxes that partially overlap
        box1 = (0, 0, 100, 100)
        box2 = (50, 50, 150, 150)
        
        overlap_left = max(box1[0], box2[0])
        overlap_bottom = max(box1[1], box2[1])
        overlap_right = min(box1[2], box2[2])
        overlap_top = min(box1[3], box2[3])
        
        # overlap should be 50,50 to 100,100
        assert overlap_left == 50
        assert overlap_bottom == 50
        assert overlap_right == 100
        assert overlap_top == 100


# test geometry operations that gis_tools uses
class TestGeometryOperations:
    """Tests for shapely geometry operations used in gis_tools"""
    
    def test_line_intersection(self):
        """Test that line intersections work"""
        line1 = LineString([(0, 0), (10, 10)])
        line2 = LineString([(0, 10), (10, 0)])
        
        intersection = line1.intersection(line2)
        
        # should intersect at (5, 5)
        assert not intersection.is_empty
        assert abs(intersection.x - 5) < 0.01
        assert abs(intersection.y - 5) < 0.01
        
    def test_polygon_clip(self):
        """Test polygon clipping logic"""
        big_polygon = Polygon([(0, 0), (100, 0), (100, 100), (0, 100)])
        clip_polygon = Polygon([(25, 25), (75, 25), (75, 75), (25, 75)])
        
        clipped = big_polygon.intersection(clip_polygon)
        
        assert clipped.area == clip_polygon.area
        
    def test_points_within_bounds(self):
        """Test if points are within polygon"""
        bounds = Polygon([(0, 0), (100, 0), (100, 100), (0, 100)])
        
        inside = Point(50, 50)
        outside = Point(200, 200)
        
        assert bounds.contains(inside)
        assert not bounds.contains(outside)
        
    def test_multipoint_total_bounds(self):
        """Test getting bounds from multiple points"""
        points = gpd.GeoSeries([Point(10, 20), Point(50, 80), Point(30, 40)])
        bounds = points.total_bounds
        
        # bounds should be [minx, miny, maxx, maxy]
        assert bounds[0] == 10  # min x
        assert bounds[1] == 20  # min y
        assert bounds[2] == 50  # max x
        assert bounds[3] == 80  # max y


class TestPathUtils:
    """Tests for path handling in gis_tools"""
    
    def test_splitext_on_shp(self):
        """Test that file extension splitting works"""
        path = "/data/coastline.shp"
        base, ext = os.path.splitext(path)
        
        assert ext == ".shp"
        assert base.endswith("coastline")
        
    def test_clipped_filename_generation(self):
        """Test generating output filenames"""
        path = "/data/shapes/coastline.shp"
        
        path_name = os.path.dirname(path) + "/"
        shp_name = os.path.basename(path)
        shp_base, shp_ext = os.path.splitext(shp_name)
        
        out_path = path_name + shp_base + "_clipped.shp"
        
        assert out_path == "/data/shapes/coastline_clipped.shp"
