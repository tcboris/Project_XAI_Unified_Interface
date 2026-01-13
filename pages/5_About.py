"""
About Page - Project Information and Documentation
"""

import streamlit as st

st.set_page_config(
    page_title="About - XAI Platform",
    page_icon="📋",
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
    .tech-badge {
        display: inline-block;
        background-color: #e9ecef;
        padding: 0.25rem 0.75rem;
        border-radius: 1rem;
        margin: 0.25rem;
        font-size: 0.9rem;
        color: #010101;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<h1 class="main-header">️ About This Project</h1>', unsafe_allow_html=True)
st.markdown("Unified XAI Platform for Multi-Modal Deep Learning Analysis.")
st.markdown("Project made by Chloé DE WILDE, Romain PAUPE, Charles PERIER, Antoine RICHARD & Thomas VALESI from DIA 3.")

st.markdown("---")

# Project overview
st.subheader("Project Overview")

st.markdown("""
This platform combines two distinct deep learning projects into a unified explainable AI system:

1. **Audio Deepfake Detection** - Identifies synthetic/manipulated audio using spectrogram analysis
2. **Lung Cancer Detection** - Analyzes chest X-rays for potential malignancy indicators

Both systems feature multiple XAI (Explainable AI) methods to make model decisions transparent and interpretable.
""")

st.markdown("---")

# Project components
st.subheader("Project Components")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### 🎵 Audio Module")
    st.write("**Model:** MobileNet")
    st.write("**Accuracy:** 91.5%")
    st.write("**Input:** WAV audio files")
    st.write("**Processing:** MEL spectrogram generation")
    st.write("**Classes:** Real vs Fake (deepfake)")
    st.write("**XAI Methods:** LIME, Grad-CAM")

with col2:
    st.markdown("### Image Module")
    st.write("**Models:** AlexNet (61M params), DenseNet (8M params)")
    st.write("**Input:** Chest X-ray images")
    st.write("**Processing:** ImageNet normalization")
    st.write("**Classes:** Benign vs Malignant")
    st.write("**XAI Methods:** LIME, Grad-CAM, SHAP")

st.markdown("---")

# Technical stack
st.subheader("Technical Stack")
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("**Deep Learning**")
    st.markdown('<span class="tech-badge">TensorFlow 2.6.2</span>', unsafe_allow_html=True)
    st.markdown('<span class="tech-badge">PyTorch 1.9</span>', unsafe_allow_html=True)
    st.markdown('<span class="tech-badge">Keras 2.6.0</span>', unsafe_allow_html=True)

with col2:
    st.markdown("**XAI Libraries**")
    st.markdown('<span class="tech-badge">LIME 0.2.0.1</span>', unsafe_allow_html=True)
    st.markdown('<span class="tech-badge">SHAP 0.40+</span>', unsafe_allow_html=True)
    st.markdown('<span class="tech-badge">Custom Grad-CAM</span>', unsafe_allow_html=True)

with col3:
    st.markdown("**Web Framework**")
    st.markdown('<span class="tech-badge">Streamlit 1.10.0</span>', unsafe_allow_html=True)
    st.markdown('<span class="tech-badge">Python 3.8</span>', unsafe_allow_html=True)
    st.markdown('<span class="tech-badge">OpenCV 4.5.5</span>', unsafe_allow_html=True)

st.markdown("---")

# XAI Methods documentation
st.subheader("XAI Methods Documentation")

# LIME Section
st.markdown("---")
st.markdown("### LIME - Local Interpretable Model-agnostic Explanations")

st.markdown("""
**How it works:**
1. Creates perturbed versions of the input
2. Gets model predictions for perturbed samples
3. Trains a simple linear model locally
4. Identifies which features matter most

**Key Parameters:**
- `num_samples`: Number of perturbed samples (default: 1000)
- `num_features`: Number of important regions to show (default: 8-10)

**Advantages:**
- Model-agnostic (works with any model)
- Intuitive visualizations
- Configurable granularity

**Supported:**
- Audio spectrograms
- Medical images
""")

# Grad-CAM Section
st.markdown("---")
st.markdown("### Grad-CAM - Gradient-weighted Class Activation Mapping")

st.markdown("""
**How it works:**
1. Performs forward pass to get predictions
2. Backpropagates gradients to target layer
3. Computes weighted combination of activation maps
4. Applies ReLU and normalization

**Key Parameters:**
- `target_layer`: Which convolutional layer to visualize (auto-detected)
- `alpha`: Heatmap overlay transparency (default: 0.4)
**Advantages:**
- Very fast (~1 second)
- Smooth, visually appealing heatmaps
- Deterministic results

**Supported:**
- Audio spectrograms (fixed implementation)
- Medical images

**Note:** Audio Grad-CAM was fixed to use the correct model (previously used VGG16 ImageNet incorrectly)
""")

# SHAP Section
st.markdown("---")
st.markdown("### SHAP - SHapley Additive exPlanations")

st.markdown("""
**How it works:**
1. Based on Shapley values from game theory
2. Creates background distribution of samples
3. Computes feature importance using coalitional game theory
4. Assigns fair attribution to each pixel/feature

**Key Parameters:**
- `background_samples`: Number of background samples (default: 50)

**Advantages:**
- Theoretically grounded
- Fair attribution guarantees
- Consistent explanations

**Disadvantages:**
- Computationally expensive (~60 seconds)
- Complex implementation

**Supported:**
- Medical images (fully functional)
            
**Unsuppported:**
- Audio spectrograms (incompatible with variable-input TensorFlow models)

**Note:** SHAP for images includes bug fixes for handling different return types (list, tuple, tensor, array)
""")

st.markdown("---")

# Implementation notes
st.subheader("Implementation Highlights")

st.markdown("""
### Key Features

**Unified Architecture:**
- Single Streamlit interface for both modalities
- Consistent XAI method API
- Shared configuration management
- Modular, reusable components

**Audio Pipeline:**
- WAV file upload → MEL spectrogram → TensorFlow model → XAI
- LIME: Adapted from original Deepfake project
- Grad-CAM: **FIXED** to use correct audio model (not VGG16)
- SHAP: Attempted but incompatible with model architecture

**Image Pipeline:**
- Image upload → Preprocessing → PyTorch model → XAI
- All XAI methods fully functional
- Wrappers around tested LungCancerDetection implementation
- SHAP includes bug fixes for edge cases

**Quality Assurance:**
- Comprehensive testing of all modules
- Error handling and user feedback
- Graceful degradation when methods unavailable
- Detailed documentation and help text
""")

st.markdown("---")

# Known issues
st.subheader("Known Limitations")

st.warning("""
**SHAP for Audio:**
- Not currently supported due to TensorFlow model compatibility issues
- Model uses variable input shape `(None, None, None, 3)`
- SHAP's GradientExplainer cannot handle this architecture
- LIME and Grad-CAM are fully functional alternatives
""")

st.info("""
**Future Improvements:**
- Investigate alternative SHAP implementations for audio
- Add batch processing capabilities
- Implement model comparison features
- Add result export functionality
""")

st.markdown("---")

# AI usage disclosure
st.subheader("AI Usage Disclosure")

st.markdown("""
This project was developed with assistance from AI tools (GitHub Copilot, Claude) for:
- Code structure and architecture design
- Documentation and comments
- Bug identification and fixes
- Best practices implementation

All code has been reviewed, tested, and validated by human developers.
""")

st.markdown("---")

# Project structure
with st.expander("Project Structure"):
    st.code("""
Unified-XAI-Platform/
├── app.py                          # Main homepage
├── config.yaml                     # Configuration
├── requirements.txt                # Dependencies
│
├── pages/                          # Streamlit pages
│   ├── 2_Audio_Analysis.py
│   ├── 3_Image_Analysis.py
│   ├── 4_Comparison.py
│   └── 5_About.py
│
├── modules/                        # Core modules
│   ├── audio_classifier.py        # Audio processing
│   └── image_classifier.py        # Image processing
│
├── xai_modules/                    # XAI implementations
│   ├── lime_audio.py              # LIME for audio
│   ├── gradcam_audio.py           # Grad-CAM for audio (FIXED)
│   ├── shap_audio.py              # SHAP for audio (incompatible)
│   ├── lime_image.py              # LIME wrapper
│   ├── gradcam_image.py           # Grad-CAM wrapper
│   ├── shap_image.py              # SHAP wrapper
│   └── compatibility_matrix.py    # XAI compatibility logic
│
└── models/                         # Model storage
    ├── audio/                     # TensorFlow SavedModel
    └── image/                     # PyTorch .pth files
""", language="text")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 1rem;'>
    ️ Unified XAI Platform | 
    Version 1.0.0 | 
    Developed January 2026
</div>
""", unsafe_allow_html=True)
