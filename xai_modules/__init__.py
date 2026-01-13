"""
XAI Modules for Unified Platform
Supports both audio and image analysis with LIME, SHAP, and Grad-CAM
"""

# Audio XAI modules
from .lime_audio import LIMEAudioExplainer, apply_lime_audio
from .gradcam_audio import GradCAMAudio, apply_gradcam_audio
from .shap_audio import SHAPAudioExplainer, apply_shap_audio

# Image XAI modules (wrappers around LungCancerDetection)
from .lime_image import LIMEImageExplainerUnified, apply_lime_image
from .gradcam_image import GradCAMImageUnified, apply_gradcam_image
from .shap_image import SHAPImageExplainerUnified, apply_shap_image

# Compatibility matrix
from .compatibility_matrix import (
    get_available_xai_methods,
    is_compatible,
    get_model_description,
    get_xai_description,
    COMPATIBILITY_MATRIX
)

__all__ = [
    # Audio
    'LIMEAudioExplainer',
    'apply_lime_audio',
    'GradCAMAudio',
    'apply_gradcam_audio',
    'SHAPAudioExplainer',
    'apply_shap_audio',
    
    # Image
    'LIMEImageExplainerUnified',
    'apply_lime_image',
    'GradCAMImageUnified',
    'apply_gradcam_image',
    'SHAPImageExplainerUnified',
    'apply_shap_image',
    
    # Compatibility
    'get_available_xai_methods',
    'is_compatible',
    'get_model_description',
    'get_xai_description',
    'COMPATIBILITY_MATRIX'
]

__version__ = '1.0.0'
