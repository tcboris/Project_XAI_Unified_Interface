"""
Audio Analysis Page - Deepfake Audio Detection with XAI
"""

import streamlit as st
import os
import sys
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')  # Set backend before importing pyplot
import matplotlib.pyplot as plt
from io import BytesIO

# Add modules to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from modules.audio_classifier import AudioClassifier
from xai_modules import LIMEAudioExplainer, GradCAMAudio, get_available_xai_methods

st.set_page_config(
    page_title="Audio Analysis - XAI Platform",
    page_icon="🔊",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #e9ecef;
        font-weight: bold;
        margin-bottom: 0.5rem;
        background: linear-gradient(90deg, #a8edea 0%, #fed6e3 100%);
        -webkit-background-clip: text;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #667eea;
    }
    .warning-box {
        background-color: #fff3cd;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #ffc107;
        margin: 1rem 0;
        color: #48494B
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<h1 class="main-header">Audio Deepfake Detection</h1>', unsafe_allow_html=True)
st.markdown("Upload an audio file to detect if it's real or deepfake using explainable AI.")

st.markdown("---")

# Initialize audio classifier
@st.cache(allow_output_mutation=True)
def load_audio_model():
    """Load audio classification model"""
    # Path to audio model
    model_path = os.path.join('..', 'Deepfake-Audio-Detection-with-XAI', 'Streamlit', 'saved_model', 'model')
    classifier = AudioClassifier(model_path=model_path)
    classifier.load_model()
    return classifier

try:
    audio_classifier = load_audio_model()
    st.success("✅ Audio model loaded successfully")
except Exception as e:
    st.error(f"❌ Error loading audio model: {e}")
    st.stop()

# File uploader
st.subheader("Upload Audio File")
uploaded_file = st.file_uploader(
    "Choose a WAV file",
    type=['wav'],
    help="Upload a WAV audio file for deepfake detection"
)

if uploaded_file is not None:
    # Create columns for layout
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Audio Player")
        st.audio(uploaded_file, format='audio/wav')
        
        # Save file
        with st.spinner("Saving audio file..."):
            audio_path = audio_classifier.save_audio_file(uploaded_file)
            st.success(f"File saved")
    
    with col2:
        st.subheader("Spectrogram")
        with st.spinner("Generating spectrogram..."):
            spectrogram_image = audio_classifier.create_spectrogram(audio_path)
            st.image(spectrogram_image, use_column_width=True)
    
    st.markdown("---")
    
    # Classification
    st.subheader("Classification Results")
    
    with st.spinner("Analyzing audio..."):
        prediction = audio_classifier.predict(spectrogram_image)
    
    # Display results
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric(
            label="Prediction",
            value=prediction['class_name'].upper(),
            delta=None
        )
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric(
            label="Confidence",
            value=f"{prediction['confidence']:.2%}",
            delta=None
        )
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric(
            label="Result",
            value="REAL" if prediction['class_name'] == 'real' else "FAKE",
            delta="Authentic" if prediction['class_name'] == 'real' else "Deepfake"
        )
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Probability bars
    st.subheader("Probability Distribution")
    col1, col2 = st.columns(2)
    
    with col1:
        st.progress(prediction['probabilities']['real'])
        st.write(f"**Real:** {prediction['probabilities']['real']:.2%}")
    
    with col2:
        st.progress(prediction['probabilities']['fake'])
        st.write(f"**Fake:** {prediction['probabilities']['fake']:.2%}")
    
    st.markdown("---")
    
    # XAI Methods
    st.subheader("Explainable AI Analysis")
    
    # Get available methods
    available_methods = get_available_xai_methods('audio_classifier', 'audio')
    
    # SHAP warning
    if 'shap' not in available_methods:
        st.markdown("""
        <div class="warning-box">
            <strong>Note:</strong> SHAP is currently not available for audio analysis due to model compatibility issues.
            LIME and Grad-CAM are fully functional.
        </div>
        """, unsafe_allow_html=True)
    
    # XAI method selector
    xai_method = st.selectbox(
        "Select XAI Method",
        options=available_methods,
        format_func=lambda x: {
            'lime': 'LIME - Local Interpretable Model-agnostic Explanations',
            'gradcam': 'Grad-CAM - Gradient-weighted Class Activation Mapping',
            'shap': 'SHAP - SHapley Additive exPlanations'
        }.get(x, x),
        help="Choose an explainability method to understand the model's decision"
    )
    
    # XAI parameters based on method
    if xai_method == 'lime':
        col1, col2 = st.columns(2)
        with col1:
            num_samples = st.slider("Number of samples", 100, 2000, 1000, 100,
                                   help="More samples = better explanation but slower")
        with col2:
            num_features = st.slider("Number of features", 4, 16, 8, 1,
                                    help="Number of important regions to highlight")
    
    # Generate XAI button
    if st.button(f"Generate {xai_method.upper()} Explanation"):
        
        try:
            with st.spinner(f"Generating {xai_method.upper()} explanation... This may take up to a minute."):
                
                if xai_method == 'lime':
                    explainer = LIMEAudioExplainer(audio_classifier.model)
                    fig, result = explainer.visualize(
                        spectrogram_image,
                        num_samples=num_samples,
                        num_features=num_features
                    )
                    
                    st.success("LIME explanation generated successfully")
                    
                    # Save to temp file for maximum compatibility
                    temp_path = os.path.join('assets', 'temp_lime.png')
                    fig.savefig(temp_path, format='png', dpi=150, bbox_inches='tight')
                    plt.close(fig)
                    st.image(temp_path, use_column_width=True)
                    
                    with st.expander("Understanding LIME Results"):
                        st.write("""
                        **LIME (Local Interpretable Model-agnostic Explanations)** highlights which parts of the spectrogram
                        influenced the model's decision:
                        - **Green regions**: Support the predicted class
                        - **Red regions**: Contradict the predicted class
                        - **White regions**: Have minimal impact
                        
                        The model focused on these specific frequency-time patterns to make its decision.
                        """)
                
                elif xai_method == 'grad-cam':
                    explainer = GradCAMAudio(audio_classifier.model)
                    fig, result = explainer.visualize(spectrogram_image)
                    
                    # Save to temp file for maximum compatibility
                    temp_path = os.path.join('assets', 'temp_gradcam.png')
                    fig.savefig(temp_path, format='png', dpi=150, bbox_inches='tight')
                    plt.close(fig)
                    st.image(temp_path, use_column_width=True)
                    
                    st.success("Grad-CAM explanation generated successfully")
                    
                    with st.expander("Understanding Grad-CAM Results"):
                        st.write("""
                        **Grad-CAM (Gradient-weighted Class Activation Mapping)** creates a heatmap showing where
                        the model "looked" to make its decision:
                        - **Red/Yellow regions**: High importance (model focused here)
                        - **Blue/Purple regions**: Low importance
                        
                        This shows which frequency bands and time segments were most influential.
                        """)
        
        except Exception as e:
            st.error(f"Error generating explanation: {e}")
            import traceback
            with st.expander("Error Details"):
                st.code(traceback.format_exc())

else:
    # Instructions when no file uploaded
    st.info("Please upload a WAV audio file to begin analysis")
    
    st.subheader("Supported Features")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("### Audio Processing")
        st.write("- WAV file support")
        st.write("- MEL spectrogram generation")
        st.write("- Real-time visualization")
    
    with col2:
        st.markdown("### Classification")
        st.write("- MobileNet architecture")
        st.write("- 91.5% accuracy")
        st.write("- Real vs Fake detection")
    
    with col3:
        st.markdown("### XAI Methods")
        st.write("- LIME explanations")
        st.write("- Grad-CAM heatmaps")
        st.write("- Interpretable results")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 1rem;'>
    Audio Deepfake Detection with Explainable AI | 
    Model: MobileNet (91.5% accuracy) | 
    XAI: LIME, Grad-CAM
</div>
""", unsafe_allow_html=True)
