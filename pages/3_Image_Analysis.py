"""
Image Analysis Page - Lung Cancer Detection with XAI
"""

import streamlit as st
import os
import sys
import matplotlib
matplotlib.use('Agg')  # Set backend before importing pyplot
import matplotlib.pyplot as plt
from io import BytesIO

# Add modules to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from modules.image_classifier import ImageClassifier
from xai_modules import (
    LIMEImageExplainerUnified,
    GradCAMImageUnified,
    SHAPImageExplainerUnified,
    get_available_xai_methods
)

st.set_page_config(
    page_title="Image Analysis - XAI Platform",
    page_icon="🏯",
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
        border-left: 4px solid #f5576c;
    }
    .info-box {
        background-color: #d1ecf1;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #0c5460;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<h1 class="main-header">Lung Cancer Detection</h1>', unsafe_allow_html=True)
st.markdown("Upload a chest X-ray image to detect potential lung cancer with explainable AI analysis.")

st.markdown("---")

# Initialize image classifier
@st.cache(allow_output_mutation=True)
def load_image_model(model_name='alexnet'):
    """Load image classification model"""
    classifier = ImageClassifier(model_name=model_name)
    classifier.load_model()
    return classifier

# Model selection
st.subheader("Model Selection")
col1, col2 = st.columns([1, 3])

with col1:
    model_name = st.selectbox(
        "Choose Model",
        options=['alexnet', 'densenet'],
        format_func=lambda x: {
            'alexnet': 'AlexNet (61M params)',
            'densenet': 'DenseNet (8M params)'
        }.get(x, x),
        help="Select the model architecture for classification"
    )

with col2:
    try:
        image_classifier = load_image_model(model_name)
        device = next(image_classifier.model.parameters()).device
        st.success(f"✅ {model_name.upper()} model loaded successfully on {device}")
    except Exception as e:
        st.error(f"❌ Error loading model: {e}")
        st.stop()

st.markdown("---")

# File uploader
st.subheader("Upload X-Ray Image")
uploaded_file = st.file_uploader(
    "Choose a chest X-ray image",
    type=['jpg', 'jpeg', 'png'],
    help="Upload a chest X-ray image for lung cancer detection"
)

if uploaded_file is not None:
    # Save and display image
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📷 Original X-Ray")
        image_path = image_classifier.save_image_file(uploaded_file)
        st.image(image_path, use_column_width=True)
    
    with col2:
        st.subheader("🔍 Classification Results")
        
        with st.spinner("Analyzing X-ray..."):
            prediction = image_classifier.predict(image_path)
        
        # Display results
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric(
            label="Prediction",
            value=prediction['class_name'].upper(),
            delta=None
        )
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric(
            label="Confidence",
            value=f"{prediction['confidence']:.2%}",
            delta=None
        )
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Probability distribution
        st.subheader("Probability Distribution")
        st.progress(prediction['probabilities']['benign'])
        st.write(f"**Benign:** {prediction['probabilities']['benign']:.2%}")
        
        st.progress(prediction['probabilities']['malignant'])
        st.write(f"**Malignant:** {prediction['probabilities']['malignant']:.2%}")
    
    st.markdown("---")
    
    # XAI Methods
    st.subheader("Explainable AI Analysis")
    
    # Get available methods
    available_methods = get_available_xai_methods('lung_cancer', 'image')
    
    st.markdown("""
    <div class="info-box">
        <strong>All XAI Methods Available:</strong> LIME, Grad-CAM, and SHAP are fully functional for medical image analysis.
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
    
    # XAI parameters
    col1, col2 = st.columns(2)
    
    if xai_method == 'lime':
        with col1:
            num_samples = st.slider("Number of samples", 100, 2000, 1000, 100,
                                   help="More samples = better explanation but slower")
        with col2:
            num_features = st.slider("Number of features", 5, 20, 10, 1,
                                    help="Number of important regions to highlight")
    
    elif xai_method == 'shap':
        with col1:
            background_samples = st.slider("Background samples", 10, 100, 50, 10,
                                         help="More samples = more accurate but slower")
    
    elif xai_method == 'grad-cam':
        with col1:
            alpha = st.slider("Overlay transparency", 0.0, 1.0, 0.4, 0.1,
                            help="Transparency of heatmap overlay")
    
    # Generate XAI button
    if st.button(f"Generate {xai_method.upper()} Explanation"):
        
        with st.spinner(f"Generating {xai_method.upper()} explanation... This may take up to 2 minutes for SHAP."):
            
            try:
                if xai_method == 'lime':
                    explainer = LIMEImageExplainerUnified(image_classifier.model)
                    fig, result = explainer.visualize_streamlit(
                        image_path,
                        num_samples=num_samples,
                        num_features=num_features
                    )
                    
                    st.success("LIME explanation generated successfully")
                    
                    # Save to temp file for maximum compatibility
                    temp_path = os.path.join('assets', 'temp_lime_img.png')
                    fig.savefig(temp_path, format='png', dpi=150, bbox_inches='tight')
                    plt.close(fig)
                    st.image(temp_path, use_column_width=True)
                    
                    with st.expander("Understanding LIME Results"):
                        st.write("""
                        **LIME** creates superpixels (groups of similar pixels) and tests which regions
                        are most important for the prediction:
                        - **Highlighted regions**: Areas that strongly influence the decision
                        - **Boundaries**: Show the segmentation used for analysis
                        - The model focused on specific anatomical features in these regions
                        """)
                
                elif xai_method == 'grad-cam':
                    try:
                        explainer = GradCAMImageUnified(image_classifier.model)
                        fig, result = explainer.visualize_streamlit(
                            image_path,
                            alpha=alpha
                        )
                        
                        st.success("Grad-CAM explanation generated successfully")
                        
                        # Save to temp file for maximum compatibility
                        temp_path = os.path.join('assets', 'temp_gradcam_img.png')
                        fig.savefig(temp_path, format='png', dpi=150, bbox_inches='tight')
                        plt.close(fig)
                        st.image(temp_path, use_column_width=True)
                        
                    except Exception as grad_err:
                        st.error(f"Error generating Grad-CAM: {str(grad_err)}")
                        import traceback
                        st.code(traceback.format_exc())
                    
                    with st.expander("Understanding Grad-CAM Results"):
                        st.write("""
                        **Grad-CAM** uses gradients flowing into the final convolutional layer to highlight
                        important regions:
                        - **Red/Yellow areas**: High importance (model focused here)
                        - **Blue/Purple areas**: Low importance
                        - Shows which anatomical structures influenced the diagnosis
                        """)
                
                elif xai_method == 'shap':
                    explainer = SHAPImageExplainerUnified(
                        image_classifier.model,
                        background_samples=background_samples
                    )
                    fig, result = explainer.visualize_streamlit(image_path)
                    
                    st.success("SHAP explanation generated successfully")
                    
                    # Save to temp file for maximum compatibility
                    temp_path = os.path.join('assets', 'temp_shap_img.png')
                    fig.savefig(temp_path, format='png', dpi=150, bbox_inches='tight')
                    plt.close(fig)
                    st.image(temp_path, use_column_width=True)
                    
                    with st.expander("Understanding SHAP Results"):
                        st.write("""
                        **SHAP** uses Shapley values from game theory to assign importance to each pixel:
                        - **Bright areas**: High impact on the prediction
                        - **Dark areas**: Low impact
                        - Based on cooperative game theory for fair attribution
                        - More computationally intensive but theoretically grounded
                        """)
                
            except Exception as e:
                st.error(f"Error generating explanation: {e}")
                import traceback
                with st.expander("Error Details"):
                    st.code(traceback.format_exc())

else:
    # Instructions when no file uploaded
    st.info("Please upload a chest X-ray image to begin analysis")
    
    st.subheader("Supported Features")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("### Image Processing")
        st.write("- JPG, PNG support")
        st.write("- ImageNet normalization")
        st.write("- 224x224 resizing")
    
    with col2:
        st.markdown("### Models")
        st.write("- AlexNet (61M params)")
        st.write("- DenseNet (8M params)")
        st.write("- Transfer learning")
    
    with col3:
        st.markdown("### XAI Methods")
        st.write("- LIME (superpixel-based)")
        st.write("- Grad-CAM (gradient-based)")
        st.write("- SHAP (Shapley values)")

# Footer
st.markdown("---")
st.markdown(f"""
<div style='text-align: center; color: #666; padding: 1rem;'>
    Lung Cancer Detection with Explainable AI | 
    Model: {model_name.upper()} | 
    XAI: LIME, Grad-CAM, SHAP
</div>
""", unsafe_allow_html=True)
