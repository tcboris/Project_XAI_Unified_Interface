"""
SHAP (SHapley Additive exPlanations) for Lung Cancer Detection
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
    "lung_shap",
    os.path.join(lung_cancer_path, "xai_modules", "shap_image.py")
)
lung_shap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lung_shap)

SHAPImageExplainer = lung_shap.SHAPImageExplainer


class SHAPImageExplainerUnified(SHAPImageExplainer):
    """
    Unified SHAP explainer for image classification
    Inherits from LungCancerDetection implementation
    """
    
    def __init__(self, model, background_samples=50, class_names=['benign', 'malignant']):
        """
        Initialize SHAP explainer
        
        Args:
            model: PyTorch model
            background_samples: Number of background samples for SHAP
            class_names: List of class names
        """
        super().__init__(model, background_samples, class_names)
    
    def visualize_streamlit(self, image_path):
        """
        Generate SHAP explanation optimized for Streamlit display
        
        Args:
            image_path: Path to input image
        
        Returns:
            Figure and result dictionary
        """
        import matplotlib.pyplot as plt
        
        result = self.explain(image_path)
        
        # Create visualization
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original image
        axes[0].imshow(result['original'])
        axes[0].set_title('Original Chest X-Ray', fontsize=12)
        axes[0].axis('off')
        
        # SHAP importance heatmap
        im = axes[1].imshow(result['shap_importance'], cmap='hot')
        axes[1].set_title('SHAP Importance Map', fontsize=12)
        axes[1].axis('off')
        plt.colorbar(im, ax=axes[1], fraction=0.046)
        
        # Overlay on original
        axes[2].imshow(result['original'])
        axes[2].imshow(result['shap_importance'], cmap='hot', alpha=0.4)
        pred = result['prediction']
        axes[2].set_title(f"SHAP Overlay\nPrediction: {pred['class_name'].upper()}\nConfidence: {pred['probabilities'][pred['class_name']]:.2%}", fontsize=12)
        axes[2].axis('off')
        
        plt.tight_layout()
        
        return fig, result


def apply_shap_image(image_path, model, background_samples=50, save_path=None):
    """
    Convenience function to apply SHAP to medical images
    
    Args:
        image_path: Path to input image
        model: PyTorch model
        background_samples: Number of background samples
        save_path: Path to save visualization
    
    Returns:
        Figure and result dictionary
    """
    explainer = SHAPImageExplainerUnified(model, background_samples)
    fig, result = explainer.visualize_streamlit(image_path)
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig, result


if __name__ == "__main__":
    print("SHAP Image Explainer - Unified Platform Wrapper")
    print("Wraps LungCancerDetection implementation for unified platform")
    print("Usage: explainer = SHAPImageExplainerUnified(model)")
    print("       fig, result = explainer.visualize_streamlit(image_path)")
