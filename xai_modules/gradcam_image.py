"""
Grad-CAM for Lung Cancer Detection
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
    "lung_gradcam",
    os.path.join(lung_cancer_path, "xai_modules", "gradcam.py")
)
lung_gradcam = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lung_gradcam)

GradCAM = lung_gradcam.GradCAM
apply_gradcam = lung_gradcam.apply_gradcam


class GradCAMImageUnified(GradCAM):
    """
    Unified Grad-CAM explainer for image classification
    Inherits from LungCancerDetection implementation
    """
    
    def __init__(self, model, target_layer=None):
        """
        Initialize Grad-CAM
        
        Args:
            model: PyTorch model
            target_layer: Target layer for visualization. If None, auto-detect
        """
        super().__init__(model, target_layer)
    
    def visualize_streamlit(self, image_path, target_class=None, alpha=0.4):
        """
        Generate Grad-CAM explanation optimized for Streamlit display
        
        Args:
            image_path: Path to input image
            target_class: Target class index. If None, use predicted class
            alpha: Overlay transparency (0-1)
        
        Returns:
            Figure and result dictionary
        """
        import matplotlib.pyplot as plt
        import torch.nn.functional as F
        
        result = self.visualize(image_path, target_class, alpha)
        
        # Create visualization
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        axes[0].imshow(result['original'])
        axes[0].set_title('Original Chest X-Ray', fontsize=12)
        axes[0].axis('off')
        
        axes[1].imshow(result['heatmap'])
        axes[1].set_title('Grad-CAM Heatmap', fontsize=12)
        axes[1].axis('off')
        
        axes[2].imshow(result['superimposed'])
        pred = result['prediction']
        axes[2].set_title(f"Overlay\nPrediction: {pred['class_name'].upper()}\nConfidence: {pred['probabilities'][pred['class_name']]:.2%}", fontsize=12)
        axes[2].axis('off')
        
        plt.tight_layout()
        
        return fig, result


def apply_gradcam_image(image_path, model, target_class=None, save_path=None):
    """
    Convenience function to apply Grad-CAM to medical images
    
    Args:
        image_path: Path to input image
        model: PyTorch model
        target_class: Target class index
        save_path: Path to save visualization
    
    Returns:
        Result dictionary from original implementation
    """
    # Use original implementation
    result = apply_gradcam(image_path, model, target_class, save_path)
    return result


if __name__ == "__main__":
    print("Grad-CAM Image Explainer - Unified Platform Wrapper")
    print("Wraps LungCancerDetection implementation for unified platform")
    print("Usage: gradcam = GradCAMImageUnified(model)")
    print("fig, result = gradcam.visualize_streamlit(image_path)")
