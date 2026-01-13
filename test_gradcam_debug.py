"""
Test Grad-CAM pour déboguer
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

print("=" * 70)
print("Testing Grad-CAM Implementations")
print("=" * 70)

# Test Audio Grad-CAM
print("\n1. Testing Audio Grad-CAM...")
try:
    import tensorflow as tf
    from xai_modules.gradcam_audio import GradCAMAudio
    from PIL import Image
    import numpy as np
    
    # Load model
    model_path = os.path.join('..', 'Deepfake-Audio-Detection-with-XAI', 'Streamlit', 'saved_model', 'model')
    model = tf.keras.models.load_model(model_path)
    print(f"   ✓ Model loaded")
    
    # Create test image
    test_img = Image.new('RGB', (224, 224), color=(100, 100, 100))
    print(f"   ✓ Test image created")
    
    # Initialize Grad-CAM
    gradcam = GradCAMAudio(model)
    print(f"   ✓ GradCAM initialized")
    
    # Generate visualization
    fig, result = gradcam.visualize(test_img)
    print(f"   ✓ Visualization generated")
    print(f"   ✓ Prediction: {result['prediction']['class_name']}")
    
except Exception as e:
    print(f"   ✗ Audio Grad-CAM failed: {e}")
    import traceback
    traceback.print_exc()

# Test Image Grad-CAM
print("\n2. Testing Image Grad-CAM...")
try:
    import torch
    from PIL import Image
    
    # Add LungCancerDetection to path
    lung_path = os.path.abspath(os.path.join('..', '..', 'LungCancerDetection', 'Code'))
    if lung_path not in sys.path:
        sys.path.insert(0, lung_path)
    
    from model_builder import create_model
    from xai_modules.gradcam_image import GradCAMImageUnified
    
    # Create model
    model = create_model('alexnet')
    print(f"   ✓ Model created")
    
    # Create test image
    test_path = 'test_xray.jpg'
    test_img = Image.new('RGB', (512, 512), color=(150, 150, 150))
    test_img.save(test_path)
    print(f"   ✓ Test image created")
    
    # Initialize Grad-CAM
    gradcam = GradCAMImageUnified(model)
    print(f"   ✓ GradCAM initialized")
    
    # Generate visualization
    fig, result = gradcam.visualize_streamlit(test_path)
    print(f"   ✓ Visualization generated")
    print(f"   ✓ Prediction: {result['prediction']['class_name']}")
    
    # Cleanup
    os.remove(test_path)
    
except Exception as e:
    print(f"   ✗ Image Grad-CAM failed: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 70)
print("Test complete")
print("=" * 70)
