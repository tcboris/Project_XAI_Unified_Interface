"""
LIME (Local Interpretable Model-agnostic Explanations) for Lung Cancer Detection
Wrapper around LungCancerDetection implementation for unified platform
"""

import sys
import os
import importlib.util

# Add LungCancerDetection to path
lung_cancer_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'LungCancerDetection', 'Code'))
if lung_cancer_path not in sys.path:
    sys.path.insert(0, lung_cancer_path)

# Import from LungCancerDetection using importlib to avoid circular import
spec = importlib.util.spec_from_file_location(
    "lung_lime",
    os.path.join(lung_cancer_path, "xai_modules", "lime_image.py")
)
lung_lime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lung_lime)

LIMEImageExplainer = lung_lime.LIMEImageExplainer
apply_lime = lung_lime.apply_lime


class LIMEImageExplainerUnified(LIMEImageExplainer):
    """
    Unified LIME explainer for image classification
    Inherits from LungCancerDetection implementation
    """
    
    def __init__(self, model, class_names=['benign', 'malignant']):
        """
        Initialize LIME explainer
        
        Args:
            model: PyTorch model
            class_names: List of class names
        """
        super().__init__(model, class_names)
    
    def visualize_streamlit(self, image_path, num_samples=1000, num_features=10):
        """
        Generate LIME explanation optimized for Streamlit display
        
        Args:
            image_path: Path to input image
            num_samples: Number of perturbed samples
            num_features: Number of superpixels to show
        
        Returns:
            Figure and result dictionary
        """
        import matplotlib.pyplot as plt
        
        result = self.explain(image_path, num_samples, num_features)
        
        # Create visualization
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        axes[0].imshow(result['original'])
        axes[0].set_title('Original Chest X-Ray', fontsize=12)
        axes[0].axis('off')
        
        axes[1].imshow(result['explanation'])
        axes[1].set_title('LIME Explanation\n(Important Regions)', fontsize=12)
        axes[1].axis('off')
        
        axes[2].imshow(result['boundaries'])
        pred = result['prediction']
        axes[2].set_title(f"Boundaries\nPrediction: {pred['class_name'].upper()}\nConfidence: {pred['probabilities'][pred['class_name']]:.2%}", fontsize=12)
        axes[2].axis('off')
        
        plt.tight_layout()
        
        return fig, result


def apply_lime_image(image_path, model, num_samples=1000, num_features=10, save_path=None):
    """
    Convenience function to apply LIME to medical images
    
    Args:
        image_path: Path to input image
        model: PyTorch model
        num_samples: Number of perturbed samples
        num_features: Number of superpixels to show
        save_path: Path to save visualization
    
    Returns:
        Result dictionary from original implementation
    """
    # Use original implementation
    result = apply_lime(image_path, model, num_samples, num_features, save_path)
    return result


if __name__ == "__main__":
    print("LIME Image Explainer - Unified Platform Wrapper")
    print("Wraps LungCancerDetection implementation for unified platform")
    print("Usage: explainer = LIMEImageExplainerUnified(model)")
    print("       fig, result = explainer.visualize_streamlit(image_path)")
