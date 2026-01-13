"""
Image Classification Module
Handles image loading, preprocessing, and classification for medical images
"""

import os
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as transforms


# Import from LungCancerDetection project
import sys
sys.path.append('../LungCancerDetection/Code')

try:
    from model_builder import create_model, load_pretrained_model
    from preprocessing import get_transform, load_and_preprocess_image, load_image_for_visualization
except ImportError:
    print("Warning: Could not import from LungCancerDetection. Make sure the path is correct.")


class ImageClassifier:
    """
    Image classifier for lung cancer detection
    Handles chest X-ray images using PyTorch models
    """
    
    def __init__(self, model_path=None, model_name='alexnet'):
        """
        Initialize image classifier
        
        Args:
            model_path: Path to trained model weights (.pth file)
            model_name: 'alexnet' or 'densenet'
        """
        self.model_path = model_path
        self.model_name = model_name
        self.model = None
        self.class_names = ['benign', 'malignant']
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    def load_model(self):
        """Load PyTorch model"""
        if self.model is None:
            if self.model_path and os.path.exists(self.model_path):
                self.model = load_pretrained_model(self.model_path, self.model_name, self.device)
            else:
                # Use ImageNet pretrained for demo
                self.model = create_model(self.model_name, pretrained=True)
                self.model.to(self.device)
                self.model.eval()
        
        return self.model
    
    def save_image_file(self, uploaded_file, save_dir='assets/uploaded_images'):
        """
        Save uploaded image file
        
        Args:
            uploaded_file: Streamlit uploaded file object
            save_dir: Directory to save file
        
        Returns:
            Path to saved file
        """
        os.makedirs(save_dir, exist_ok=True)
        file_path = os.path.join(save_dir, uploaded_file.name)
        
        with open(file_path, 'wb') as f:
            f.write(uploaded_file.getbuffer())
        
        return file_path
    
    def predict(self, image_path):
        """
        Predict class from image
        
        Args:
            image_path: Path to image file
        
        Returns:
            dict with prediction results
        """
        # Ensure model is loaded
        if self.model is None:
            self.load_model()
        
        # Load and preprocess image
        image_tensor = load_and_preprocess_image(image_path, mode='inference')
        image_tensor = image_tensor.to(self.device)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probabilities = F.softmax(outputs, dim=1)
            confidence, predicted_class = torch.max(probabilities, 1)
        
        # Convert to numpy
        probs_numpy = probabilities.cpu().numpy()[0]
        class_idx = predicted_class.item()
        confidence_score = confidence.item()
        
        result = {
            'class_idx': class_idx,
            'class_name': self.class_names[class_idx],
            'confidence': confidence_score,
            'probabilities': {
                'benign': float(probs_numpy[0]),
                'malignant': float(probs_numpy[1])
            },
            'raw_output': outputs.cpu().numpy()[0]
        }
        
        return result
    
    def process_image(self, image_file, save_dir='assets/uploaded_images'):
        """
        Complete pipeline: save image → classify
        
        Args:
            image_file: Streamlit uploaded file
            save_dir: Directory to save image
        
        Returns:
            tuple: (image_path, prediction_result)
        """
        # Save image file
        image_path = self.save_image_file(image_file, save_dir)
        
        # Classify
        result = self.predict(image_path)
        
        return image_path, result


def get_image_info(image_path):
    """
    Get image file information
    
    Args:
        image_path: Path to image file
    
    Returns:
        dict with image information
    """
    image = Image.open(image_path)
    
    info = {
        'size': image.size,
        'mode': image.mode,
        'format': image.format,
        'width': image.width,
        'height': image.height
    }
    
    return info


if __name__ == "__main__":
    # Test image classifier
    print("Image Classifier module loaded successfully")
    print("Class names:", ImageClassifier().class_names)
    print(f"Device: {ImageClassifier().device}")
