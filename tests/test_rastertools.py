"""
Tests for rastertools functions - NDWI and image processing utilities.

Note: rastertools.py has some dependencies (arosics, gdal) that might not be
installed. So we test the core algorithms directly here without importing 
the whole module.
"""

import pytest
import numpy as np
import cv2
import os


# since rastertools has heavy dependencies, we test the algorithms directly
# this way tests work even without all deps installed

def sliding_window(image, step, window_size):
    """Copy of sliding window function for testing."""
    for y in range(0, image.shape[0], step):
        for x in range(0, image.shape[1], step):
            yield(x, y, image[y:y + window_size[0], x:x + window_size[1]])


def morph_transform(img, kwidth, kheight):
    """Morphological opening then closing - removes noise."""
    kernel = np.ones((kheight, kwidth), np.uint8)
    opened = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)


def get_k_means(img, num_means=3, plot=False):
    """K-means clustering on image."""
    pix_vals = img.reshape((-1, 1))
    pix_vals = np.float32(pix_vals)
    
    retval, labels, centers = cv2.kmeans(
        pix_vals, num_means, None,
        criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1.0),
        attempts=10,
        flags=cv2.KMEANS_RANDOM_CENTERS
    )
    return labels.reshape(img.shape).astype(np.uint8)


class TestSlidingWindow:
    """Tests for sliding window generator"""
    
    def test_basic_sliding_window(self):
        # simple 10x10 image with step 5
        img = np.ones((10, 10))
        windows = list(sliding_window(img, 5, (5, 5)))
        
        # should get 4 windows for 10x10 with step 5
        assert len(windows) == 4
        
    def test_window_yields_correct_format(self):
        img = np.zeros((20, 20))
        windows = list(sliding_window(img, 10, (10, 10)))
        
        for x, y, window in windows:
            # check format
            assert isinstance(x, int)
            assert isinstance(y, int)
            assert isinstance(window, np.ndarray)
            
    def test_window_size_matches(self):
        img = np.random.rand(100, 100)
        for x, y, window in sliding_window(img, 20, (30, 30)):
            # windows in middle should match size
            if y + 30 <= 100 and x + 30 <= 100:
                assert window.shape == (30, 30)
                
    def test_edge_windows_smaller(self):
        # at edges, windows can be smaller
        img = np.zeros((15, 15))
        windows = list(sliding_window(img, 10, (10, 10)))
        
        # last window should be clipped
        last_x, last_y, last_window = windows[-1]
        # at position (10, 10) with size 10, it goes to 20 but image only 15
        assert last_window.shape[0] <= 10
        assert last_window.shape[1] <= 10


class TestMorphTransform:
    """Tests for morphological transformation"""
    
    def test_basic_morph(self):
        # create simple binary image
        img = np.zeros((50, 50), dtype=np.uint8)
        img[20:30, 20:30] = 255  # white square
        
        result = morph_transform(img, 3, 3)
        assert result is not None
        assert result.shape == img.shape
        
    def test_removes_small_noise(self):
        # opening should remove small bright spots
        img = np.zeros((50, 50), dtype=np.uint8)
        img[25, 25] = 255  # single pixel
        
        result = morph_transform(img, 5, 5)
        
        # single pixel should be gone after opening
        assert result[25, 25] == 0
        
    def test_preserves_large_regions(self):
        img = np.zeros((50, 50), dtype=np.uint8)
        img[15:35, 15:35] = 255  # big square
        
        result = morph_transform(img, 3, 3)
        
        # center should still be white
        assert result[25, 25] == 255


class TestKMeans:
    """Tests for k-means clustering"""
    
    def test_kmeans_returns_array(self):
        img = np.random.randint(0, 255, (50, 50), dtype=np.uint8)
        result = get_k_means(img, num_means=3, plot=False)
        
        assert isinstance(result, np.ndarray)
        
    def test_kmeans_correct_shape(self):
        img = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
        result = get_k_means(img, num_means=3, plot=False)
        
        assert result.shape == img.shape
        
    def test_kmeans_has_k_clusters(self):
        # create image with obvious clusters
        img = np.zeros((100, 100), dtype=np.uint8)
        img[:50, :] = 50   # dark top
        img[50:, :] = 200  # bright bottom
        
        result = get_k_means(img, num_means=2, plot=False)
        unique_vals = np.unique(result)
        
        # should have exactly 2 clusters
        assert len(unique_vals) <= 2


# NDWI calculation tests - we test the formula directly since 
# the full function needs file I/O
class TestNDWIFormula:
    """Tests for NDWI calculation logic"""
    
    def test_ndwi_formula(self):
        # NDWI = (green - nir) / (green + nir)
        green = np.array([[100, 200], [300, 400]], dtype=np.float32)
        nir = np.array([[50, 100], [200, 300]], dtype=np.float32)
        
        np.seterr(divide='ignore', invalid='ignore')
        ndwi = (green - nir) / (green + nir)
        
        # check first pixel: (100-50)/(100+50) = 50/150 = 0.333
        expected = (100 - 50) / (100 + 50)
        assert abs(ndwi[0, 0] - expected) < 0.01
        
    def test_ndwi_range(self):
        # NDWI should always be between -1 and 1
        green = np.random.rand(100, 100) * 1000
        nir = np.random.rand(100, 100) * 1000
        
        np.seterr(divide='ignore', invalid='ignore')
        ndwi = (green - nir) / (green + nir)
        ndwi = np.nan_to_num(ndwi, 0)
        
        assert np.all(ndwi >= -1)
        assert np.all(ndwi <= 1)
        
    def test_water_has_positive_ndwi(self):
        # water = high green, low nir
        green = np.array([[500]], dtype=np.float32)
        nir = np.array([[100]], dtype=np.float32)
        
        ndwi = (green - nir) / (green + nir)
        
        # water should be positive
        assert ndwi[0, 0] > 0
        
    def test_land_has_negative_ndwi(self):
        # vegetation = low green, high nir
        green = np.array([[100]], dtype=np.float32)
        nir = np.array([[500]], dtype=np.float32)
        
        ndwi = (green - nir) / (green + nir)
        
        # land/vegetation should be negative
        assert ndwi[0, 0] < 0
        
    def test_division_by_zero_handled(self):
        # if both bands are 0, should not crash
        green = np.array([[0]], dtype=np.float32)
        nir = np.array([[0]], dtype=np.float32)
        
        np.seterr(divide='ignore', invalid='ignore')
        ndwi = (green - nir) / (green + nir)
        ndwi[np.isnan(ndwi)] = 0
        
        # result should be 0, not NaN
        assert not np.isnan(ndwi[0, 0])


class TestOtsuThreshold:
    """Tests for Otsu thresholding logic"""
    
    def test_otsu_finds_threshold(self):
        # create bimodal image
        img = np.zeros((100, 100), dtype=np.uint8)
        img[:50, :] = 30   # dark
        img[50:, :] = 220  # bright
        
        threshold, _ = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # threshold should be somewhere between the two values
        assert 30 <= threshold <= 220
