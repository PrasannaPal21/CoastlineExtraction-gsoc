"""
Tests for the configuration loading system.

Testing load_config.py functions to make sure config loading works properly.
"""

import pytest
import json
import os
from load_config import (
    load_config, 
    get_image_path, 
    get_shapefile_path,
    get_ground_truth_path
)


def test_load_config_loads_successfully(sample_config_path):
    """Test that config file loads without errors."""
    config = load_config(sample_config_path)
    assert config is not None
    assert isinstance(config, dict)


def test_config_has_required_fields(sample_config_path):
    """Check if config has all the fields we need."""
    config = load_config(sample_config_path)
    
    # these fields should exist
    assert "image_folder" in config
    assert "image_files" in config
    assert "shapefile_folder" in config
    assert "shapefiles" in config


def test_get_image_path_returns_string(sample_config_path):
    """Make sure get_image_path returns a valid path string."""
    config = load_config(sample_config_path)
    path = get_image_path(config, 0)
    
    assert isinstance(path, str)
    assert len(path) > 0


def test_get_image_path_contains_filename(sample_config_path):
    """Verify the returned path has the actual filename in it."""
    config = load_config(sample_config_path)
    path = get_image_path(config, 0)
    
    # path should contain the filename from config
    filename = config['image_files'][0]
    assert filename in path


def test_get_shapefile_path_works(sample_config_path):
    """Test shapefile path helper."""
    config = load_config(sample_config_path)
    path = get_shapefile_path(config, 0)
    
    assert isinstance(path, str)
    shapefile_name = config['shapefiles'][0]
    assert shapefile_name in path


def test_config_with_invalid_json_fails(temp_dir):
    """Test that invalid JSON raises an error."""
    # create a bad json file
    bad_config = os.path.join(temp_dir, 'bad_config.json')
    with open(bad_config, 'w') as f:
        f.write("{ this is not valid json }")
    
    with pytest.raises(json.JSONDecodeError):
        load_config(bad_config)


def test_missing_config_file_fails():
    """Test that missing file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_config('nonexistent_file.json')


def test_get_ground_truth_path(sample_config_path):
    """Test ground truth path function."""
    config = load_config(sample_config_path)
    path = get_ground_truth_path(config, 0)
    
    assert isinstance(path, str)
    # should have ground truth in the path somewhere
    assert 'ground_truth' in path.lower() or config['ground_truth_files'][0] in path


def test_config_paths_use_correct_separators(sample_config_path):
    """Make sure paths work on this OS."""
    config = load_config(sample_config_path)
    img_path = get_image_path(config, 0)
    
    # path should use os.sep or forward slashes
    # just checking it's a valid path format
    assert '\\\\' not in img_path  # no double backslashes
