"""
Simple test script to verify the environment setup and test basic NDWI calculation.
This script loads the config, reads a sample image, and calculates NDWI without the full labeling pipeline.
"""

import rasterio as rio
import numpy as np
from matplotlib import pyplot as plt
import os

# Import config loading
from load_config import load_config, get_image_path

def test_ndwi_calculation():
    print("="*60)
    print("Testing CoastlineExtraction Environment")
    print("="*60)
    
    # Load configuration
    config = load_config()
    print("\n✓ Config loaded successfully")
    
    # Get first image path
    image_path = get_image_path(config, 0)
    print(f"\n✓ Image path: {image_path}")
    
    # Check if file exists
    if not os.path.exists(image_path):
        print(f"\n✗ ERROR: Image file not found: {image_path}")
        return False
    print(f"✓ Image file exists")
    
    # Open image and check bands
    with rio.open(image_path) as src:
        print(f"\n✓ Image opened successfully")
        print(f"  - Image size: {src.width} x {src.height} pixels")
        print(f"  - Number of bands: {src.count}")
        print(f"  - CRS: {src.crs}")
        print(f"  - Bounds: {src.bounds}")
        print(f"  - Resolution: {abs(src.transform[0]):.2f} meters")
        
        # Read green and NIR bands
        if src.count >= 2:
            green = src.read(2).astype(np.float32)
            print(f"\n✓ Green band loaded (Band 2)")
            print(f"  - Min: {green.min():.2f}, Max: {green.max():.2f}")
        
        if src.count >= 4:
            nir = src.read(src.count).astype(np.float32)  # Last band is NIR
            print(f"✓ NIR band loaded (Band {src.count})")
            print(f"  - Min: {nir.min():.2f}, Max: {nir.max():.2f}")
            
            # Calculate NDWI
            np.seterr(divide='ignore', invalid='ignore')
            ndwi = (green - nir) / (green + nir)
            ndwi[np.isnan(ndwi)] = 0
            print(f"\n✓ NDWI calculated successfully")
            print(f"  - NDWI range: {ndwi.min():.3f} to {ndwi.max():.3f}")
            print(f"  - Mean NDWI: {ndwi.mean():.3f}")
            
            # Save a quick visualization
            output_dir = "test_results"
            os.makedirs(output_dir, exist_ok=True)
            
            plt.figure(figsize=(10, 8))
            plt.imshow(ndwi, cmap='RdBu')
            plt.colorbar(label='NDWI Value')
            plt.title('NDWI Test Calculation')
            plt.axis('off')
            output_path = os.path.join(output_dir, 'ndwi_test.png')
            plt.savefig(output_path)
            plt.close()
            print(f"\n✓ Visualization saved to: {output_path}")
            
        else:
            print(f"\n✗ ERROR: Not enough bands. Expected at least 4, got {src.count}")
            return False
    
    print("\n" + "="*60)
    print("✓✓✓ ALL TESTS PASSED! ✓✓✓")
    print("="*60)
    return True

if __name__ == "__main__":
    try:
        success = test_ndwi_calculation()
        exit(0 if success else 1)
    except Exception as e:
        print(f"\n✗ ERROR: {str(e)}")
        import traceback
        traceback.print_exc()
        exit(1)
