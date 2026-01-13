"""
LIME (Local Interpretable Model-agnostic Explanations) for Audio Classification
Explains audio deepfake predictions on MEL spectrograms
"""

import numpy as np
import matplotlib.pyplot as plt
from lime import lime_image
from skimage.segmentation import mark_boundaries
from tensorflow.keras.preprocessing.image import img_to_array


class LIMEAudioExplainer:
    """
    LIME explainer for audio classification via spectrogram analysis
    """
    
    def __init__(self, model, class_names=['real', 'fake']):
        """
        Initialize LIME explainer
        
        Args:
            model: TensorFlow/Keras model
            class_names: List of class names
        """
        self.model = model
        self.class_names = class_names
        self.explainer = lime_image.LimeImageExplainer()
    
    def predict_fn(self, images):
        """
        Prediction function for LIME
        
        Args:
            images: Numpy array of spectrogram images (N, H, W, C) in range [0, 1]
        
        Returns:
            Numpy array of probabilities (N, num_classes)
        """
        # LIME provides images in [0, 1] range, already normalized
        predictions = self.model.predict(images)
        return predictions
    
    def explain(self, spectrogram_image, num_samples=1000, num_features=8, hide_rest=True, positive_only=False):
        """
        Generate LIME explanation for a spectrogram
        
        Args:
            spectrogram_image: PIL Image or numpy array of spectrogram
            num_samples: Number of perturbed samples
            num_features: Number of superpixels to show in explanation
            hide_rest: Whether to hide non-important regions
            positive_only: Show only features with positive contribution
        
        Returns:
            dict: Explanation results
        """
        # Convert to numpy array if PIL Image
        if hasattr(spectrogram_image, 'size'):
            # PIL Image
            img_array = img_to_array(spectrogram_image)
        else:
            # Already numpy array
            img_array = np.array(spectrogram_image)
        
        # Normalize to [0, 1]
        img_normalized = img_array / 255.0
        
        # Get prediction
        img_batch = np.expand_dims(img_normalized, axis=0)
        prediction = self.model.predict(img_batch)
        predicted_class = np.argmax(prediction)
        
        # Generate explanation
        explanation = self.explainer.explain_instance(
            img_normalized.astype('float64'),
            self.predict_fn,
            top_labels=2,
            hide_color=0 if hide_rest else None,
            num_samples=num_samples
        )
        
        # Get image and mask for predicted class
        temp, mask = explanation.get_image_and_mask(
            predicted_class,
            positive_only=positive_only,
            num_features=num_features,
            hide_rest=hide_rest
        )
        
        # Create visualization with boundaries
        boundaries_image = mark_boundaries(temp, mask)
        
        result = {
            'original': (img_normalized * 255).astype(np.uint8),
            'explanation': (temp * 255).astype(np.uint8),
            'boundaries': (boundaries_image * 255).astype(np.uint8),
            'mask': mask,
            'prediction': {
                'class_idx': int(predicted_class),
                'class_name': self.class_names[predicted_class],
                'probabilities': {
                    self.class_names[0]: float(prediction[0][0]),
                    self.class_names[1]: float(prediction[0][1])
                }
            },
            'lime_explanation': explanation
        }
        
        return result
    
    def visualize(self, spectrogram_image, num_samples=1000, num_features=8, save_path=None):
        """
        Generate and visualize LIME explanation
        
        Args:
            spectrogram_image: PIL Image or numpy array of spectrogram
            num_samples: Number of perturbed samples
            num_features: Number of superpixels to show
            save_path: Path to save visualization
        
        Returns:
            Matplotlib figure and result dictionary
        """
        result = self.explain(spectrogram_image, num_samples, num_features)
        
        # Create visualization
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        axes[0].imshow(result['original'])
        axes[0].set_title('Original Spectrogram')
        axes[0].axis('off')
        
        axes[1].imshow(result['explanation'])
        axes[1].set_title('LIME Explanation\n(Important Regions)')
        axes[1].axis('off')
        
        axes[2].imshow(result['boundaries'])
        pred = result['prediction']
        axes[2].set_title(f"Boundaries\nPrediction: {pred['class_name']} ({pred['probabilities'][pred['class_name']]:.2%})")
        axes[2].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
        
        return fig, result


def apply_lime_audio(spectrogram_image, model, num_samples=1000, num_features=8, save_path=None):
    """
    Convenience function to apply LIME to audio spectrogram
    
    Args:
        spectrogram_image: PIL Image or numpy array of spectrogram
        model: TensorFlow/Keras model
        num_samples: Number of perturbed samples
        num_features: Number of superpixels to show
        save_path: Path to save visualization
    
    Returns:
        Figure and result dictionary
    """
    explainer = LIMEAudioExplainer(model)
    fig, result = explainer.visualize(spectrogram_image, num_samples, num_features, save_path)
    return fig, result


if __name__ == "__main__":
    print("LIME Audio Explainer - Ready for integration")
    print("Usage: explainer = LIMEAudioExplainer(model)")
    print("       fig, result = explainer.visualize(spectrogram_image)")
