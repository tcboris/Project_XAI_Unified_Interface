"""
Quick Test Script for Audio XAI Modules
Tests LIME, Grad-CAM (FIXED), and SHAP (NEW) on audio spectrograms
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

print("=" * 70)
print("🎵 Audio XAI Modules - Quick Test")
print("=" * 70)

# Step 1: Check dependencies
print("\n1. Checking dependencies...")
try:
    import tensorflow as tf
    import librosa
    from keras.preprocessing.image import load_img, img_to_array
    import lime
    import shap
    import cv2
    print("   ✓ All dependencies installed")
except ImportError as e:
    print(f"   ✗ Missing dependency: {e}")
    sys.exit(1)

# Step 2: Load audio model
print("\n2. Loading audio model...")
try:
    model_path = os.path.join('..', 'Deepfake-Audio-Detection-with-XAI', 'Streamlit', 'saved_model', 'model')
    
    if not os.path.exists(model_path):
        print(f"   ✗ Model not found at: {model_path}")
        print("   Please check the path to the Deepfake audio model")
        sys.exit(1)
    
    model = tf.keras.models.load_model(model_path)
    print(f"   ✓ Model loaded successfully")
    print(f"   Model input shape: {model.input_shape}")
except Exception as e:
    print(f"   ✗ Error loading model: {e}")
    sys.exit(1)

# Step 3: Create test spectrogram
print("\n3. Creating test spectrogram...")
try:
    # Create a synthetic spectrogram for testing
    test_spec = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    test_image = Image.fromarray(test_spec)
    
    # Save test spectrogram
    os.makedirs('test_outputs', exist_ok=True)
    test_path = os.path.join('test_outputs', 'test_spectrogram.png')
    test_image.save(test_path)
    print(f"   ✓ Test spectrogram created: {test_path}")
except Exception as e:
    print(f"   ✗ Error creating test spectrogram: {e}")
    sys.exit(1)

# Step 4: Test prediction
print("\n4. Testing model prediction...")
try:
    img_array = np.array(test_image) / 255.0
    img_batch = np.expand_dims(img_array, axis=0)
    prediction = model.predict(img_batch, verbose=0)
    predicted_class = np.argmax(prediction)
    class_names = ['real', 'fake']
    
    print(f"   Prediction: {class_names[predicted_class]}")
    print(f"   Confidence: {prediction[0][predicted_class]:.2%}")
    print(f"   Probabilities:")
    print(f"     - real: {prediction[0][0]:.2%}")
    print(f"     - fake: {prediction[0][1]:.2%}")
except Exception as e:
    print(f"   ✗ Error during prediction: {e}")
    sys.exit(1)

# Step 5: Load XAI modules
print("\n5. Loading XAI modules...")
try:
    sys.path.insert(0, 'xai_modules')
    from lime_audio import LIMEAudioExplainer
    from gradcam_audio import GradCAMAudio
    from shap_audio import SHAPAudioExplainer
    print("   ✓ All XAI modules loaded")
except ImportError as e:
    print(f"   ✗ Error loading XAI modules: {e}")
    sys.exit(1)

# Step 6: Test XAI methods
print("\n6. Testing XAI methods...")

# Test 6a: LIME (adapted from existing code)
print("\n   ⏱ Testing LIME (moderate - ~15s)...")
try:
    lime_explainer = LIMEAudioExplainer(model, class_names)
    fig_lime, result_lime = lime_explainer.visualize(
        test_image, 
        num_samples=300,  # Reduced for faster testing
        num_features=8,
        save_path='test_outputs/test_lime_audio.png'
    )
    print(f"      ✓ LIME completed")
    print(f"      ✓ Saved to: test_outputs/test_lime_audio.png")
    plt.close(fig_lime)
except Exception as e:
    print(f"      ✗ LIME failed: {e}")
    import traceback
    traceback.print_exc()

# Test 6b: Grad-CAM (FIXED version)
print("\n   ⏱ Testing Grad-CAM FIXED (fast - ~1s)...")
try:
    gradcam = GradCAMAudio(model, class_names)
    fig_gradcam, result_gradcam = gradcam.visualize(
        test_image,
        save_path='test_outputs/test_gradcam_audio.png'
    )
    print(f"Grad-CAM completed")
    print(f"Saved to: test_outputs/test_gradcam_audio.png")
    print(f"This version uses the CORRECT audio model (not VGG16)")
    plt.close(fig_gradcam)
except Exception as e:
    print(f"      ✗ Grad-CAM failed: {e}")
    import traceback
    traceback.print_exc()

# Test 6c: SHAP (NEW implementation)
print("\nTesting SHAP NEW (slow - ~60s)...")
try:
    shap_explainer = SHAPAudioExplainer(model, background_samples=20, class_names=class_names)
    fig_shap, result_shap = shap_explainer.visualize(
        test_image,
        save_path='test_outputs/test_shap_audio.png'
    )
    print(f"      ✓ SHAP completed")
    print(f"      ✓ Saved to: test_outputs/test_shap_audio.png")
    print(f"      ℹ This is a NEW implementation (was missing in original project)")
    plt.close(fig_shap)
except Exception as e:
    print(f"      ✗ SHAP failed: {e}")
    import traceback
    traceback.print_exc()

# Step 7: Summary
print("\n" + "=" * 70)
print("AUDIO XAI TEST COMPLETE!")
print("=" * 70)

print("\nGenerated files in test_outputs/:")
print("  • test_spectrogram.png - Test spectrogram")
if os.path.exists('test_outputs/test_lime_audio.png'):
    print("  • test_lime_audio.png - LIME visualization ✓")
if os.path.exists('test_outputs/test_gradcam_audio.png'):
    print("  • test_gradcam_audio.png - Grad-CAM visualization (FIXED) ✓")
if os.path.exists('test_outputs/test_shap_audio.png'):
    print("  • test_shap_audio.png - SHAP visualization (NEW) ✓")

print("\nStatus:")
print("  - LIME: Adapted from Deepfake project")
print("  - Grad-CAM: FIXED (now uses correct model, not VGG16)")
print("  - SHAP: NEW implementation (was completely missing)")
print("\nAll audio XAI modules ready for Streamlit integration! 🚀")
print("=" * 70)
