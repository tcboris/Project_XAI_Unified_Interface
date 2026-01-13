"""
Grad-CAM for Audio Classification - FIXED VERSION
Uses the CORRECT audio model (not VGG16 ImageNet)
"""

import numpy as np
import cv2
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.image import img_to_array


class GradCAMAudio:
    """
    Grad-CAM for audio spectrogram classification
    """
    
    def __init__(self, model, class_names=['real', 'fake']):
        """
        Initialize Grad-CAM
        
        Args:
            model: TensorFlow/Keras model (the ACTUAL audio model, not VGG16)
            class_names: List of class names
        """
        self.model = model
        self.class_names = class_names
        
        # Find the last convolutional layer in the model
        self.last_conv_layer = self._find_last_conv_layer()
        
        if self.last_conv_layer is None:
            raise ValueError("No convolutional layer found in model")
        
        # Create gradient model
        self.grad_model = tf.keras.models.Model(
            [self.model.inputs],
            [self.last_conv_layer.output, self.model.output]
        )
    
    def _find_last_conv_layer(self):
        """Find the last convolutional layer in the model"""
        for layer in reversed(self.model.layers):
            # Check if it's a Conv2D layer
            if 'conv' in layer.name.lower() or isinstance(layer, tf.keras.layers.Conv2D):
                print(f"Using layer: {layer.name}")
                return layer
            # Check if it's a Model (for nested models like MobileNet)
            if isinstance(layer, tf.keras.Model):
                for sublayer in reversed(layer.layers):
                    if 'conv' in sublayer.name.lower() or isinstance(sublayer, tf.keras.layers.Conv2D):
                        print(f"Using sublayer: {sublayer.name}")
                        return sublayer
        return None
    
    def generate_cam(self, spectrogram_image, class_idx=None):
        """
        Generate Grad-CAM heatmap
        
        Args:
            spectrogram_image: PIL Image or numpy array of spectrogram
            class_idx: Target class index. If None, use predicted class
        
        Returns:
            Heatmap, superimposed image, predicted class
        """
        # Convert to array if PIL Image
        if hasattr(spectrogram_image, 'size'):
            img_array = img_to_array(spectrogram_image)
        else:
            img_array = np.array(spectrogram_image)
        
        # Normalize to [0, 1]
        img_normalized = img_array / 255.0
        
        # Expand dimensions for batch
        x = np.expand_dims(img_normalized, axis=0)
        
        # Forward pass to get prediction
        with tf.GradientTape() as tape:
            last_conv_output, predictions = self.grad_model(x)
            
            # Get class to visualize
            if class_idx is None:
                class_idx = tf.argmax(predictions[0]).numpy()
            
            # Get score for target class
            class_output = predictions[:, class_idx]
        
        # Compute gradients
        grads = tape.gradient(class_output, last_conv_output)
        
        # Global average pooling of gradients
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        
        # Weight feature maps by gradients
        last_conv_output = last_conv_output[0]
        heatmap = last_conv_output @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        
        # ReLU and normalize
        heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
        heatmap = heatmap.numpy()
        
        # Resize heatmap to match input image size
        heatmap_resized = cv2.resize(heatmap, (img_array.shape[1], img_array.shape[0]))
        
        # Convert to colormap
        heatmap_colored = np.uint8(255 * heatmap_resized)
        heatmap_colored = cv2.applyColorMap(heatmap_colored, cv2.COLORMAP_JET)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        
        # Superimpose on original
        superimposed = heatmap_colored * 0.4 + img_array * 0.6
        superimposed = np.uint8(superimposed)
        
        return heatmap_colored, superimposed, int(class_idx), predictions[0].numpy()
    
    def visualize(self, spectrogram_image, class_idx=None, save_path=None):
        """
        Generate and visualize Grad-CAM
        
        Args:
            spectrogram_image: PIL Image or numpy array of spectrogram
            class_idx: Target class index. If None, use predicted class
            save_path: Path to save visualization
        
        Returns:
            Figure and result dictionary
        """
        # Convert to array
        if hasattr(spectrogram_image, 'size'):
            img_array = img_to_array(spectrogram_image)
        else:
            img_array = np.array(spectrogram_image)
        
        # Generate CAM
        heatmap, superimposed, predicted_class, probabilities = self.generate_cam(
            spectrogram_image, class_idx
        )
        
        # Create visualization
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        axes[0].imshow(img_array.astype(np.uint8))
        axes[0].set_title('Original Spectrogram')
        axes[0].axis('off')
        
        axes[1].imshow(heatmap)
        axes[1].set_title('Grad-CAM Heatmap')
        axes[1].axis('off')
        
        axes[2].imshow(superimposed)
        class_name = self.class_names[predicted_class]
        confidence = probabilities[predicted_class]
        axes[2].set_title(f"Overlay\nPrediction: {class_name} ({confidence:.2%})")
        axes[2].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
        
        result = {
            'heatmap': heatmap,
            'superimposed': superimposed,
            'original': img_array.astype(np.uint8),
            'prediction': {
                'class_idx': predicted_class,
                'class_name': class_name,
                'probabilities': {
                    self.class_names[0]: float(probabilities[0]),
                    self.class_names[1]: float(probabilities[1])
                }
            }
        }
        
        return fig, result


def apply_gradcam_audio(spectrogram_image, model, class_idx=None, save_path=None):
    """
    Convenience function to apply Grad-CAM to audio spectrogram
    
    Args:
        spectrogram_image: PIL Image or numpy array of spectrogram
        model: TensorFlow/Keras model (CORRECT audio model)
        class_idx: Target class index
        save_path: Path to save visualization
    
    Returns:
        Figure and result dictionary
    """
    gradcam = GradCAMAudio(model)
    fig, result = gradcam.visualize(spectrogram_image, class_idx, save_path)
    return fig, result


if __name__ == "__main__":
    print("Grad-CAM Audio Explainer - FIXED VERSION")
    print("This version uses the CORRECT audio model, not VGG16 ImageNet")
    print("Usage: gradcam = GradCAMAudio(model)")
    print("       fig, result = gradcam.visualize(spectrogram_image)")
