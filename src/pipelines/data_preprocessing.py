import tensorflow as tf
import numpy as np
import rasterio
import rioxarray
from PIL import Image
from tensorflow import layers
from tensorflow import keras
# 🚨 CHANGE THIS LINE: Use keras.utils for image preprocessing
from keras.utils import load_img, img_to_array 

# ... rest of the file content ...

IMG_SIZE = 224

def load_and_preprocess_image(image_path: str) -> np.ndarray:
    try:
        img = load_img(image_path, target_size=(IMG_SIZE, IMG_SIZE))
        img_array = img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        return img_array
    except FileNotFoundError:
        print(f"Error: Image file not found at {image_path}")
        return np.zeros((1, IMG_SIZE, IMG_SIZE, 3))
    except Exception as e:
        print(f"Error processing image: {e}")
        return np.zeros((1, IMG_SIZE, IMG_SIZE, 3))

def mock_ndvi_to_vit_input(geo_patch_path: str) -> np.ndarray:
    try:
        mock_ndvi = np.random.rand(IMG_SIZE, IMG_SIZE).astype(np.float32)
        ndvi_rgb = np.stack([mock_ndvi]*3, axis=-1)
        ndvi_rgb = (ndvi_rgb * 255).astype(np.uint8)
        ndvi_rgb = np.expand_dims(ndvi_rgb, axis=0)
        return ndvi_rgb
    except Exception as e:
        print(f"Error mocking geospatial data processing: {e}. Returning zeros.")
        return np.zeros((1, IMG_SIZE, IMG_SIZE, 3))

if __name__ == '__main__':
    test_path = '../../data/test_patch.jpg' 
    print(f"Testing standard image load from {test_path}...")
    
    print("\nTesting mock geospatial NDVI input...")
    ndvi_input = mock_ndvi_to_vit_input("mock_geotiff.tif")
    print(f"Mock NDVI input shape (Batch, H, W, C): {ndvi_input.shape}")