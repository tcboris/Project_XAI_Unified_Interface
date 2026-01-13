"""
Comparison Page - Side-by-side XAI Method Comparison
"""

import streamlit as st
import os
import sys
import time
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from io import BytesIO

# Add modules to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from modules.audio_classifier import AudioClassifier
from modules.image_classifier import ImageClassifier
from xai_modules import (
    LIMEAudioExplainer, GradCAMAudio,
    LIMEImageExplainerUnified, GradCAMImageUnified, SHAPImageExplainerUnified,
    get_available_xai_methods
)

st.set_page_config(
    page_title="XAI Comparison - XAI Platform",
    page_icon="📊",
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
    .metric-box {
        background-color: #e9ecef;
        padding: 0.75rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<h1 class="main-header">XAI Methods Comparison</h1>', unsafe_allow_html=True)
st.markdown("Compare multiple XAI methods side-by-side on the same input to understand their different perspectives.")

st.markdown("---")

# Input type selection
st.subheader("Step 1: Select Input Type")
input_type = st.radio("Choose input type:", ["Audio", "Image"], horizontal=True)

st.markdown("---")

# File upload
st.subheader("Step 2: Upload File")

if input_type == "Audio":
    uploaded_file = st.file_uploader("Upload audio file (.wav)", type=['wav'])
else:
    uploaded_file = st.file_uploader("Upload chest X-ray image", type=['png', 'jpg', 'jpeg'])

if uploaded_file is not None:
    st.success(f"File uploaded: {uploaded_file.name}")
    
    # Save uploaded file
    file_path = os.path.join('assets', uploaded_file.name)
    with open(file_path, 'wb') as f:
        f.write(uploaded_file.getbuffer())
    
    # Display preview
    st.markdown("---")
    st.subheader("Preview")
    
    if input_type == "Audio":
        st.audio(file_path)
        
        # Generate spectrogram
        audio_classifier = AudioClassifier(
            model_path=os.path.join('..', 'Deepfake-Audio-Detection-with-XAI', 'Streamlit', 'saved_model', 'model')
        )
        spectrogram_image = audio_classifier.create_spectrogram(file_path)
        
        col1, col2 = st.columns(2)
        with col1:
            st.image(spectrogram_image, caption="Spectrogram", use_column_width=True)
        with col2:
            prediction = audio_classifier.predict(spectrogram_image)
            st.metric("Prediction", prediction['class_name'].upper())
            st.metric("Confidence", f"{prediction['confidence']:.2%}")
    else:
        image = Image.open(file_path)
        col1, col2 = st.columns(2)
        with col1:
            st.image(image, caption="Uploaded Image", use_column_width=True)
        with col2:
            # For images, let user select model
            model_name = st.selectbox("Select Model", ["AlexNet", "DenseNet"])
            image_classifier = ImageClassifier(model_name=model_name.lower())
            
            prediction = image_classifier.predict(file_path)
            st.metric("Prediction", prediction['class_name'].upper())
            st.metric("Confidence", f"{prediction['probabilities'][prediction['class_name']]:.2%}")
    
    st.markdown("---")
    
    # Method selection
    st.subheader("Step 3: Select XAI Methods to Compare")
    
    available_methods = get_available_xai_methods(input_type=input_type.lower())
    
    # Let user select 2-3 methods
    selected_methods = st.multiselect(
        "Choose 2-3 methods for comparison:",
        options=available_methods,
        default=available_methods[:2] if len(available_methods) >= 2 else available_methods,
        format_func=lambda x: {
            'lime': 'LIME - Local Interpretable Model-agnostic Explanations',
            'grad-cam': 'Grad-CAM - Gradient-weighted Class Activation Mapping',
            'shap': 'SHAP - SHapley Additive exPlanations'
        }.get(x, x),
        help="Select 2-3 methods to compare their explanations"
    )
    
    if len(selected_methods) < 2:
        st.warning("Please select at least 2 methods for comparison")
    elif len(selected_methods) > 3:
        st.warning("Maximum 3 methods can be compared at once")
    else:
        st.info(f"Comparing {len(selected_methods)} methods: {', '.join([m.upper() for m in selected_methods])}")
        
        # Parameters for methods
        with st.expander("Advanced Parameters (Optional)"):
            col1, col2, col3 = st.columns(3)
            with col1:
                if 'lime' in selected_methods:
                    st.markdown("**LIME Parameters:**")
                    lime_samples = st.slider("Number of samples", 100, 1000, 500, 100)
                    lime_features = st.slider("Number of features", 4, 12, 8, 1)
            with col2:
                if 'shap' in selected_methods:
                    st.markdown("**SHAP Parameters:**")
                    shap_samples = st.slider("Background samples", 10, 50, 20, 10)
            with col3:
                if 'grad-cam' in selected_methods:
                    st.markdown("**Grad-CAM Parameters:**")
                    gradcam_alpha = st.slider("Overlay alpha", 0.0, 1.0, 0.4, 0.1)
        
        st.markdown("---")
        
        # Compare button
        if st.button("Compare Selected Methods", key="compare_btn"):
            st.subheader("Comparison Results")
            
            # Store results and timing
            results = {}
            timings = {}
            
            # Create columns for side-by-side comparison
            cols = st.columns(len(selected_methods))
            
            for idx, method in enumerate(selected_methods):
                with cols[idx]:
                    st.markdown(f"### {method.upper()}")
                    
                    with st.spinner(f"Generating {method.upper()}..."):
                        start_time = time.time()
                        
                        try:
                            if input_type == "Audio":
                                if method == 'lime':
                                    explainer = LIMEAudioExplainer(audio_classifier.model)
                                    fig, result = explainer.visualize(
                                        spectrogram_image,
                                        num_samples=lime_samples if 'lime_samples' in locals() else 500,
                                        num_features=lime_features if 'lime_features' in locals() else 8
                                    )
                                elif method == 'grad-cam':
                                    explainer = GradCAMAudio(audio_classifier.model)
                                    fig, result = explainer.visualize(spectrogram_image)
                            
                            else:  # Image
                                if method == 'lime':
                                    explainer = LIMEImageExplainerUnified(image_classifier.model)
                                    fig, result = explainer.visualize_streamlit(
                                        file_path,
                                        num_samples=lime_samples if 'lime_samples' in locals() else 300,
                                        num_features=lime_features if 'lime_features' in locals() else 8
                                    )
                                elif method == 'grad-cam':
                                    explainer = GradCAMImageUnified(image_classifier.model)
                                    fig, result = explainer.visualize_streamlit(
                                        file_path,
                                        alpha=gradcam_alpha if 'gradcam_alpha' in locals() else 0.4
                                    )
                                elif method == 'shap':
                                    explainer = SHAPImageExplainerUnified(
                                        image_classifier.model,
                                        background_samples=shap_samples if 'shap_samples' in locals() else 20
                                    )
                                    fig, result = explainer.visualize_streamlit(file_path)
                            
                            # Save and display
                            temp_path = os.path.join('assets', f'temp_compare_{method}.png')
                            fig.savefig(temp_path, format='png', dpi=120, bbox_inches='tight')
                            plt.close(fig)
                            
                            st.image(temp_path, use_column_width=True)
                            
                            elapsed = time.time() - start_time
                            timings[method] = elapsed
                            results[method] = result
                            
                            st.markdown(f'<div class="metric-box"><strong>Time:</strong> {elapsed:.2f}s</div>', unsafe_allow_html=True)
                            st.success("Complete")
                            
                        except Exception as e:
                            st.error(f"Error: {str(e)}")
                            timings[method] = None
            
            # Summary comparison table
            st.markdown("---")
            st.subheader("Performance Summary")
            
            summary_cols = st.columns(len(selected_methods) + 1)
            
            with summary_cols[0]:
                st.markdown("**Metric**")
                st.write("Execution Time")
                st.write("Speed Rating")
                st.write("Interpretability")
            
            for idx, method in enumerate(selected_methods):
                with summary_cols[idx + 1]:
                    st.markdown(f"**{method.upper()}**")
                    if timings.get(method):
                        st.write(f"{timings[method]:.2f}s")
                        if timings[method] < 5:
                            st.write("Fast")
                        elif timings[method] < 30:
                            st.write("Moderate")
                        else:
                            st.write("Slow")
                    else:
                        st.write("Error")
                        st.write("-")
                    
            
            st.markdown("---")
            st.markdown("### Insights")
            
            if timings:
                fastest = min(timings, key=timings.get)
                slowest = max(timings, key=timings.get)
                total_time = sum(timings.values())
                
                st.write(f"""
                **Comparison of {len(selected_methods)} methods completed:**
                - **Fastest method:** {fastest.upper()} ({timings[fastest]:.2f}s)
                - **Slowest method:** {slowest.upper()} ({timings[slowest]:.2f}s)
                - **Total time:** {total_time:.2f}s
                
                Each method provides a different perspective on the model's decision. Use multiple methods
                to gain a comprehensive understanding of what features the model focuses on.
                """)

else:
    # Instructions when no file uploaded
    st.info("Please upload a file to begin comparison")
    
    st.markdown("---")
    st.subheader("How to Use Comparison Tool")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("### Step 1")
        st.write("Select Audio or Image analysis")
    
    with col2:
        st.markdown("### Step 2")
        st.write("Upload your audio (.wav) or image file")
    
    with col3:
        st.markdown("### Step 3")
        st.write("Select 2-3 XAI methods and compare side-by-side")
    
    st.markdown("---")
    st.subheader("Method Overview")
    
    comparison_data = {
        "Method": ["LIME", "Grad-CAM", "SHAP"],
        "Type": ["Model-agnostic", "Gradient-based", "Game theory"],
        "Speed": ["Moderate (~30s)", "Fast (~1s)", "Slow (~60s)"],
        "Interpretability": ["High", "High", "Very High"],
        "Audio Support": ["✅ Yes", "✅ Yes", "❌ No"],
        "Image Support": ["✅ Yes", "✅ Yes", "✅ Yes"],
    }
    
    st.table(comparison_data)
