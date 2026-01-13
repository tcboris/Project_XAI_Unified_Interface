"""
Unified XAI Platform - Main Application
Multi-modal classification with explainable AI
"""

import streamlit as st
import os
import sys

# Page configuration
st.set_page_config(
    page_title="Accueil",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Add custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .feature-card {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 20px;
        margin: 10px 0;
    }
    .metric-card {
        background-color: #e8f4f8;
        border-left: 5px solid #1f77b4;
        padding: 15px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

def main():
    # Header
    st.markdown('<div class="main-header">Unified XAI Platform</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Multi-Modal Classification with Explainable AI</div>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Introduction
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("## Welcome")
        st.markdown("""
        This platform integrates **two powerful XAI systems** into a single unified interface:
        
        1. **Deepfake Audio Detection** - Detects real vs. fake audio using neural networks
        2. **Lung Cancer Detection** - Identifies malignant tumors in chest X-rays
        
        ### Key Features:
        - Multi-modal input: Upload audio (.wav) or images (.png, .jpg)
        - Multiple models: Choose from MobileNet, AlexNet, DenseNet
        - 3 XAI techniques: LIME, SHAP, Grad-CAM for model interpretability
        - Side-by-side comparison: Compare different XAI methods
        - Smart filtering: Only compatible XAI methods shown per input type
        """)
    
    with col2:
        st.markdown("### Quick Stats")
        
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Supported Input Types", "2", delta="Audio + Image")
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Available Models", "3", delta="MobileNet, AlexNet, DenseNet")
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("XAI Methods", "3", delta="LIME, SHAP, Grad-CAM")
        st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Navigation cards
    st.markdown("## Get Started")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown('<div class="feature-card">', unsafe_allow_html=True)
        st.markdown("### Audio Analysis")
        st.markdown("Upload audio files and detect deepfakes using MobileNet")
        if st.button("Analyze Audio →", key="audio_btn"):
            st.switch_page("pages/2_Audio_Analysis.py")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="feature-card">', unsafe_allow_html=True)
        st.markdown("### Image Analysis")
        st.markdown("Upload chest X-rays and detect lung cancer using AlexNet/DenseNet")
        if st.button("Analyze Image →", key="image_btn"):
            st.switch_page("pages/3_Image_Analysis.py")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        st.markdown('<div class="feature-card">', unsafe_allow_html=True)
        st.markdown("### Comparison")
        st.markdown("Compare multiple XAI methods side-by-side")
        if st.button("Compare Methods →", key="compare_btn"):
            st.switch_page("pages/4_Comparison.py")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col4:
        st.markdown('<div class="feature-card">', unsafe_allow_html=True)
        st.markdown("### About")
        st.markdown("Learn about the project and XAI methods")
        if st.button("Learn More →", key="about_btn"):
            st.switch_page("pages/5_About.py")
        st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    # XAI Methods Overview
    st.markdown("## XAI Methods Available")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("### LIME")
        st.markdown("**Local Interpretable Model-agnostic Explanations**")
        st.info("Speed: Moderate (30-60s)")
        st.markdown("""
        - Explains predictions locally
        - Uses superpixel perturbations
        - Model-agnostic approach
        - Highly interpretable
        """)
    
    with col2:
        st.markdown("### SHAP")
        st.markdown("**SHapley Additive exPlanations**")
        st.warning("Speed: Slow (60-120s)")
        st.markdown("""
        - Based on game theory
        - Shapley value computation
        - Theoretical guarantees
        - Comprehensive analysis
        """)
    
    with col3:
        st.markdown("### Grad-CAM")
        st.markdown("**Gradient-weighted Class Activation Mapping**")
        st.success("Speed: Fast (1-2s)")
        st.markdown("""
        - Gradient-based visualization
        - CNN-specific method
        - Quick results
        - Visual heatmaps
        """)
    
    st.markdown("---")
    
    # Footer
    st.markdown("### Documentation & Support")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("**User Guide**")
        st.markdown("Step-by-step instructions for using the platform")
    
    with col2:
        st.markdown("**Technical Details**")
        st.markdown("Model architectures, XAI algorithms, and performance metrics")
    
    with col3:
        st.markdown("**FAQ**")
        st.markdown("Common questions and troubleshooting tips")
    
    st.markdown("---")
    
    # Credits
    with st.expander("Project Credits & AI Usage"):
        st.markdown("""
        ### Team Members - TD Group DIA 3
        - Chloé DE WILDE
        - Romain PAUPE
        - Charles PERIER
        - Antoine RICHARD
        - Thomas VALESI
        
        ### Generative AI Usage Statement
        This project was developed with assistance from:
        - **Tool Used**: GitHub Copilot / Claude 3.5 Sonnet
        - **Purpose**: 
          - Code refactoring and modularization
          - XAI implementation (SHAP, LIME, Grad-CAM)
          - Documentation writing
          - Architecture design for unified platform
          - Debugging and optimization
        
        ### Original Projects
        - **Deepfake Audio Detection**: [Original GitHub Repository]
        - **Lung Cancer Detection**: [Original GitHub Repository]
        
        ### References
        - LIME: Ribeiro et al., "Why Should I Trust You?"
        - SHAP: Lundberg & Lee, "A Unified Approach to Interpreting Model Predictions"
        - Grad-CAM: Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks"
        """)


if __name__ == "__main__":
    main()
