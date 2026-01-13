"""
SHAP (SHapley Additive exPlanations) for Audio Classification - NEW IMPLEMENTATION
Uses Shapley values to explain audio deepfake predictions on spectrograms
"""

import numpy as np
import matplotlib.pyplot as plt
import shap
from keras.preprocessing.image import img_to_array
import tensorflow as tf


class SHAPAudioExplainer:
    """
    SHAP explainer for audio classification via spectrogram analysis
    """
    
    def __init__(self, model, background_samples=50, class_names=['real', 'fake']):
        """
        Initialize SHAP explainer
        
        Args:
            model: TensorFlow/Keras model
            background_samples: Number of background samples for SHAP
            class_names: List of class names
        """
        self.model = model
        self.class_names = class_names
        self.background_samples = background_samples
        self.explainer = None
    
    def _create_background_data(self, spectrogram_array, num_samples=None):
        """
        Create background data by adding noise to the input spectrogram
        
        Args:
            spectrogram_array: Input spectrogram as numpy array (H, W, C)
            num_samples: Number of background samples
        
        Returns:
            Background data array
        """
        if num_samples is None:
            num_samples = self.background_samples
        
        # Normalize
        spec_normalized = spectrogram_array / 255.0
        
        # Create noisy versions as background
        background = []
        for _ in range(num_samples):
            noise = np.random.randn(*spec_normalized.shape) * 0.05
            noisy_spec = np.clip(spec_normalized + noise, 0, 1)
            background.append(noisy_spec)
        
        return np.array(background)
    
    def _initialize_explainer(self, background_data):
        """
        Initialize SHAP GradientExplainer with background data
        
        Args:
            background_data: Array of background spectrograms (N, H, W, C)
        """
        # For models with variable input shape, we need to use DeepExplainer instead
        # or pass local_smoothing parameter
        try:
            self.explainer = shap.GradientExplainer(
                self.model, 
                background_data,
                local_smoothing=0  # Disable local smoothing for variable input models
            )
        except:
            # Fallback: use smaller background if still fails
            self.explainer = shap.GradientExplainer(self.model, background_data[:10])
    
    def explain(self, spectrogram_image, ranked_outputs=1):
        """
        Generate SHAP explanation for a spectrogram
        
        Args:
            spectrogram_image: PIL Image or numpy array of spectrogram
            ranked_outputs: Number of top outputs to explain
        
        Returns:
            dict: Explanation results
        """
        # Convert to numpy array
        if hasattr(spectrogram_image, 'size'):
            img_array = img_to_array(spectrogram_image)
        else:
            img_array = np.array(spectrogram_image)
        
        # Normalize
        img_normalized = img_array / 255.0
        
        # Create background data
        background_data = self._create_background_data(img_array)
        
        # Initialize explainer
        self._initialize_explainer(background_data)
        
        # Get prediction
        img_batch = np.expand_dims(img_normalized, axis=0)
        prediction = self.model.predict(img_batch, verbose=0)
        predicted_class = np.argmax(prediction)
        
        # Calculate SHAP values
        # For TensorFlow models with variable input, we need to be explicit about shape
        try:
            shap_values = self.explainer.shap_values(img_batch, ranked_outputs=ranked_outputs)
        except (TypeError, ValueError) as e:
            # Fallback: compute without ranked_outputs
            print(f"      ℹ SHAP using fallback method (model has variable input shape)")
            shap_values = self.explainer.shap_values(img_batch)
        
        # Process SHAP values
        if isinstance(shap_values, (list, tuple)):
            # List/tuple of arrays, one for each class
            if len(shap_values) > predicted_class:
                shap_values_class = shap_values[predicted_class]
            else:
                shap_values_class = shap_values[0]
        else:
            shap_values_class = shap_values
        
        # Convert to numpy if needed
        if isinstance(shap_values_class, tf.Tensor):
            shap_values_class = shap_values_class.numpy()
        
        # Ensure it's a numpy array
        if not isinstance(shap_values_class, np.ndarray):
            shap_values_class = np.array(shap_values_class)
        
        # Remove batch dimension if present
        if shap_values_class.ndim == 4:  # (B, H, W, C)
            shap_values_class = shap_values_class[0]
        
        # Sum across channels to get overall importance
        if shap_values_class.ndim == 3:  # (H, W, C)
            shap_importance = np.sum(np.abs(shap_values_class), axis=2)
        elif shap_values_class.ndim == 2:  # (H, W)
            shap_importance = np.abs(shap_values_class)
        else:
            # Unexpected shape, try to reshape
            h, w = img_array.shape[:2]
            if shap_values_class.size == h * w:
                shap_importance = np.abs(shap_values_class).reshape(h, w)
            else:
                # Use square root approach
                side = int(np.sqrt(shap_values_class.size))
                shap_importance = np.abs(shap_values_class[:side*side]).reshape(side, side)
        
        # Normalize for visualization
        shap_importance_norm = (shap_importance - shap_importance.min()) / \
                              (shap_importance.max() - shap_importance.min() + 1e-8)
        
        result = {
            'shap_values': shap_values,
            'shap_importance': shap_importance_norm,
            'original': img_array.astype(np.uint8),
            'prediction': {
                'class_idx': int(predicted_class),
                'class_name': self.class_names[predicted_class],
                'probabilities': {
                    self.class_names[0]: float(prediction[0][0]),
                    self.class_names[1]: float(prediction[0][1])
                }
            }
        }
        
        return result
    
    def visualize(self, spectrogram_image, save_path=None):
        """
        Generate and visualize SHAP explanation
        
        Args:
            spectrogram_image: PIL Image or numpy array of spectrogram
            save_path: Path to save visualization
        
        Returns:
            Figure and result dictionary
        """
        result = self.explain(spectrogram_image)
        
        # Create visualization
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original spectrogram
        axes[0].imshow(result['original'])
        axes[0].set_title('Original Spectrogram')
        axes[0].axis('off')
        
        # SHAP importance heatmap
        im = axes[1].imshow(result['shap_importance'], cmap='hot')
        axes[1].set_title('SHAP Importance Map')
        axes[1].axis('off')
        plt.colorbar(im, ax=axes[1], fraction=0.046)
        
        # Overlay on original
        axes[2].imshow(result['original'])
        axes[2].imshow(result['shap_importance'], cmap='hot', alpha=0.4)
        pred = result['prediction']
        axes[2].set_title(f"SHAP Overlay\nPrediction: {pred['class_name']} ({pred['probabilities'][pred['class_name']]:.2%})")
        axes[2].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
        
        return fig, result


def apply_shap_audio(spectrogram_image, model, background_samples=50, save_path=None):
    """
    Convenience function to apply SHAP to audio spectrogram
    
    Args:
        spectrogram_image: PIL Image or numpy array of spectrogram
        model: TensorFlow/Keras model
        background_samples: Number of background samples
        save_path: Path to save visualization
    
    Returns:
        Figure and result dictionary
    """
    explainer = SHAPAudioExplainer(model, background_samples)
    fig, result = explainer.visualize(spectrogram_image, save_path)
    return fig, result


if __name__ == "__main__":
    print("SHAP Audio Explainer - NEW IMPLEMENTATION")
    print("This is a NEW module implementing SHAP for audio spectrograms")
    print("Usage: explainer = SHAPAudioExplainer(model)")
    print("       fig, result = explainer.visualize(spectrogram_image)")
