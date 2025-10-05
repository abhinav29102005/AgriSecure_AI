import tensorflow as tf
import numpy as np
import os
from keras.models import load_model

# Import core custom functions and classes
from .models.vit_architecture import build_vit_model, Patches, PatchEncoder, create_transformer_block 
from .pipelines.data_preprocessing import load_and_preprocess_image, mock_ndvi_to_vit_input

# Configuration (must match vit_architecture.py)
IMG_SIZE = 224
NUM_CLASSES = 30
MODEL_PATH = '../../saved_models/vit_agri_model.h5' 

# Mock class names for demonstration purposes (30 classes from PlantDoc)
MOCK_CLASS_NAMES = [
    f'Class_{i}' for i in range(NUM_CLASSES)
]

def load_trained_model():
    """
    Loads the ViT model, including custom layers, handling the custom_objects dictionary.
    """
    custom_objects = {
        'Patches': Patches,
        'PatchEncoder': PatchEncoder,
        # Note: create_transformer_block is a function, not a layer class, but 
        # its components (like MultiHeadAttention) are standard Keras layers. 
        # We include custom layer classes Patches and PatchEncoder.
    }

    if os.path.exists(MODEL_PATH):
        try:
            # Load the actual trained model
            model = load_model(MODEL_PATH, custom_objects=custom_objects)
            print("Model loaded successfully from saved file.")
            return model
        except Exception as e:
            print(f"Error loading saved model: {e}. Building untraind model structure.")
    
    # Fallback: Build the untraind model structure if the file is missing or corrupted
    model = build_vit_model(num_classes=NUM_CLASSES)
    return model

def predict_crop_disease(image_path: str, is_geospatial: bool = False):
    """
    Main prediction function using the loaded ViT model.
    """
    model = load_trained_model()
    
    if is_geospatial:
        input_data = mock_ndvi_to_vit_input(image_path)
    else:
        input_data = load_and_preprocess_image(image_path)
        
    if input_data.size == 0:
        return {"error": "Could not load or preprocess image data."}

    # Scale to [0, 1] range as done in model building
    input_data = input_data / 255.0
    
    # Run prediction
    predictions = model.predict(input_data)
    
    # Get the top prediction
    predicted_class_index = np.argmax(predictions[0])
    confidence = predictions[0][predicted_class_index]
    predicted_label = MOCK_CLASS_NAMES[predicted_class_index]
    
    result = {
        "label": predicted_label,
        "confidence": float(confidence),
        "all_predictions": predictions[0].tolist()
    }
    return result


if __name__ == '__main__':
    print("--- AgriSecure AI Predictor Service Initialized ---")
    
    # Mock file paths from the data directory
    test_rgb_path = '../../data/test_patch.jpg'
    
    # 1. Test standard RGB image prediction (Requires test_patch.jpg)
    print(f"\nTesting Prediction on standard image: {test_rgb_path}")
    mock_result = predict_crop_disease(test_rgb_path, is_geospatial=False)
    print(f"RGB Prediction Result (Mock): {mock_result}")
    
    # 2. Test Geospatial (Mock NDVI) prediction (Requires mock function in data_preprocessing.py)
    test_geo_path = 'mock_geotiff.tif'
    print(f"\nTesting Prediction on mock geospatial (NDVI) input: {test_geo_path}")
    mock_geo_result = predict_crop_disease(test_geo_path, is_geospatial=True)
    print(f"NDVI Prediction Result (Mock): {mock_geo_result}")