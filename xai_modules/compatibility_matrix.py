"""
XAI Compatibility Matrix
Defines which XAI methods are compatible with which input types
"""

# Compatibility matrix: True = compatible, False = incompatible
COMPATIBILITY_MATRIX = {
    'audio': {
        'LIME': True,
        'SHAP': False,  # Not compatible with variable-input TensorFlow models
        'Grad-CAM': True,
    },
    'image': {
        'LIME': True,
        'SHAP': True,
        'Grad-CAM': True,
    }
}

# Model compatibility with input types
MODEL_COMPATIBILITY = {
    'audio': ['MobileNet'],
    'image': ['AlexNet', 'DenseNet']
}

# XAI method descriptions
XAI_DESCRIPTIONS = {
    'LIME': {
        'name': 'Local Interpretable Model-agnostic Explanations',
        'speed': 'Moderate (30-60s)',
        'description': 'Explains predictions by approximating the model locally with an interpretable model using superpixel perturbations.',
        'pros': 'Model-agnostic, interpretable',
        'cons': 'Sampling-based (slower)',
        'icon': '🔍'
    },
    'SHAP': {
        'name': 'SHapley Additive exPlanations',
        'speed': 'Slow (60-120s)',
        'description': 'Uses Shapley values from game theory to compute feature importance with theoretical guarantees.',
        'pros': 'Theoretically sound, comprehensive',
        'cons': 'Computationally expensive',
        'icon': '📊'
    },
    'Grad-CAM': {
        'name': 'Gradient-weighted Class Activation Mapping',
        'speed': 'Fast (1-2s)',
        'description': 'Uses gradients flowing into the final convolutional layer to produce a coarse localization map.',
        'pros': 'Very fast, visual',
        'cons': 'CNN-specific, less detailed',
        'icon': '🔥'
    }
}

# Model descriptions
MODEL_DESCRIPTIONS = {
    'MobileNet': {
        'type': 'audio',
        'framework': 'TensorFlow',
        'accuracy': 91.5,
        'params': '~4M',
        'task': 'Deepfake Audio Detection',
        'classes': ['Real', 'Fake']
    },
    'AlexNet': {
        'type': 'image',
        'framework': 'PyTorch',
        'accuracy': 84.2,
        'params': '~61M',
        'task': 'Lung Cancer Detection',
        'classes': ['Benign', 'Malignant']
    },
    'DenseNet': {
        'type': 'image',
        'framework': 'PyTorch',
        'accuracy': 87.8,
        'params': '~8M',
        'task': 'Lung Cancer Detection',
        'classes': ['Benign', 'Malignant']
    }
}


def get_available_xai_methods(model_type=None, input_type='audio'):
    """
    Get available XAI methods for a given input type
    
    Args:
        model_type: Legacy parameter (ignored, kept for compatibility)
        input_type: 'audio' or 'image'
    
    Returns:
        List of available XAI method names (lowercase)
    """
    if input_type not in COMPATIBILITY_MATRIX:
        return []
    
    methods = [method for method, compatible in COMPATIBILITY_MATRIX[input_type].items() if compatible]
    # Return lowercase for consistency
    return [m.lower() for m in methods]


def get_available_models(input_type):
    """
    Get available models for a given input type
    
    Args:
        input_type: 'audio' or 'image'
    
    Returns:
        List of available model names
    """
    return MODEL_COMPATIBILITY.get(input_type, [])


def is_compatible(input_type, xai_method):
    """
    Check if an XAI method is compatible with an input type
    
    Args:
        input_type: 'audio' or 'image'
        xai_method: XAI method name
    
    Returns:
        Boolean indicating compatibility
    """
    if input_type not in COMPATIBILITY_MATRIX:
        return False
    
    return COMPATIBILITY_MATRIX[input_type].get(xai_method, False)


def get_xai_description(xai_method):
    """Get detailed description of an XAI method"""
    return XAI_DESCRIPTIONS.get(xai_method, {})


def get_model_description(model_name):
    """Get detailed description of a model"""
    return MODEL_DESCRIPTIONS.get(model_name, {})


if __name__ == "__main__":
    # Test the compatibility matrix
    print("Audio XAI methods:", get_available_xai_methods('audio'))
    print("Image XAI methods:", get_available_xai_methods('image'))
    print("Audio models:", get_available_models('audio'))
    print("Image models:", get_available_models('image'))
    print("\nLIME compatible with audio?", is_compatible('audio', 'LIME'))
    print("Grad-CAM compatible with image?", is_compatible('image', 'Grad-CAM'))
