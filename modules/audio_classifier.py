"""
Audio Classification Module
Handles audio file processing, spectrogram generation, and classification
"""

import os
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
import tensorflow as tf
from PIL import Image


class AudioClassifier:
    """
    Audio classifier for deepfake detection
    Converts audio to spectrograms and classifies using TensorFlow model
    """
    
    def __init__(self, model_path):
        """
        Initialize audio classifier
        
        Args:
            model_path: Path to TensorFlow SavedModel
        """
        self.model_path = model_path
        self.model = None
        self.class_names = ['real', 'fake']
        self.input_size = (224, 224)
    
    def load_model(self):
        """Load TensorFlow model"""
        if self.model is None:
            self.model = tf.keras.models.load_model(self.model_path)
        return self.model
    
    def save_audio_file(self, uploaded_file, save_dir='assets/uploaded_audio'):
        """
        Save uploaded audio file
        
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
    
    def create_spectrogram(self, audio_path, save_path='assets/temp_spectrograms/spectrogram.png'):
        """
        Create MEL spectrogram from audio file
        
        Args:
            audio_path: Path to audio file
            save_path: Path to save spectrogram image
        
        Returns:
            PIL Image of spectrogram
        """
        # Create directory if needed
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        # Load audio file
        y, sr = librosa.load(audio_path)
        
        # Create MEL spectrogram
        mel_spec = librosa.feature.melspectrogram(y=y, sr=sr)
        log_mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
        
        # Create figure
        fig = plt.figure(figsize=(10, 4))
        ax = fig.add_subplot(1, 1, 1)
        fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
        
        # Display spectrogram
        librosa.display.specshow(log_mel_spec, sr=sr, x_axis='time', y_axis='mel', ax=ax)
        
        # Save figure
        plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
        plt.close()
        
        # Load as PIL Image, convert to RGB, and resize
        spec_image = Image.open(save_path)
        spec_image = spec_image.convert('RGB')  # Convert RGBA to RGB
        spec_image = spec_image.resize(self.input_size)
        
        return spec_image
    
    def predict(self, spectrogram_image):
        """
        Predict class from spectrogram
        
        Args:
            spectrogram_image: PIL Image of spectrogram
        
        Returns:
            dict with prediction results
        """
        # Ensure model is loaded
        if self.model is None:
            self.load_model()
        
        # Ensure image is RGB (3 channels)
        if spectrogram_image.mode != 'RGB':
            spectrogram_image = spectrogram_image.convert('RGB')
        
        # Preprocess image
        img_array = np.array(spectrogram_image)
        img_array = img_array / 255.0  # Normalize
        img_batch = np.expand_dims(img_array, axis=0)
        
        # Predict
        predictions = self.model.predict(img_batch, verbose=0)
        class_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][class_idx])
        
        result = {
            'class_idx': int(class_idx),
            'class_name': self.class_names[class_idx],
            'confidence': confidence,
            'probabilities': {
                'real': float(predictions[0][0]),
                'fake': float(predictions[0][1])
            },
            'raw_predictions': predictions[0]
        }
        
        return result
    
    def process_audio(self, audio_file, save_dir='assets/uploaded_audio'):
        """
        Complete pipeline: save audio → create spectrogram → classify
        
        Args:
            audio_file: Streamlit uploaded file
            save_dir: Directory to save audio
        
        Returns:
            tuple: (spectrogram_image, prediction_result, audio_path)
        """
        # Save audio file
        audio_path = self.save_audio_file(audio_file, save_dir)
        
        # Create spectrogram
        spec_path = f"assets/temp_spectrograms/{audio_file.name}_spec.png"
        spectrogram = self.create_spectrogram(audio_path, spec_path)
        
        # Classify
        result = self.predict(spectrogram)
        
        return spectrogram, result, audio_path


def get_audio_info(audio_path):
    """
    Get audio file information
    
    Args:
        audio_path: Path to audio file
    
    Returns:
        dict with audio information
    """
    y, sr = librosa.load(audio_path)
    
    duration = librosa.get_duration(y=y, sr=sr)
    
    info = {
        'duration': duration,
        'sample_rate': sr,
        'samples': len(y),
        'channels': 1  # Librosa loads as mono by default
    }
    
    return info


if __name__ == "__main__":
    # Test audio classifier
    print("Audio Classifier module loaded successfully")
    print("Class names:", AudioClassifier(None).class_names)
