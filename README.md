# 🔬 Unified XAI Platform

A comprehensive multi-modal explainable AI platform that combines **Deepfake Audio Detection** and **Lung Cancer Detection** with interpretable machine learning techniques.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Technologies](#technologies)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Usage Guide](#usage-guide)
- [Project Structure](#project-structure)
- [XAI Methods](#xai-methods)
- [Known Limitations](#known-limitations)
- [AI Usage Statement](#ai-disclamer)
- [Credits](#credits)


---

## 🎯 Overview

This project integrates two separate XAI systems into a unified interface:

1. **Deepfake Audio Detection** - Classifies audio as real or AI-generated using MobileNet
2. **Lung Cancer Detection** - Identifies malignant tumors in chest X-rays using AlexNet/DenseNet

The platform provides three explainability techniques (LIME, Grad-CAM, SHAP) to help users understand model decisions, with automatic compatibility filtering based on input type.

---

## ✨ Features

### Multi-Modal Support
- **Audio Analysis**: Upload WAV files for deepfake detection
- **Image Analysis**: Upload chest X-rays for cancer detection
- **Side-by-Side Comparison**: Compare multiple XAI methods simultaneously

### Explainable AI Techniques
- **LIME** (Local Interpretable Model-agnostic Explanations)
  - Model-agnostic approach
  - Superpixel-based explanations
  - ~30-60s execution time

- **Grad-CAM** (Gradient-weighted Class Activation Mapping)
  - CNN-specific heatmaps
  - Fast execution (~1-2s)
  - Visual attention maps

- **SHAP** (SHapley Additive exPlanations)
  - Game theory-based attribution
  - Theoretical guarantees
  - ~60-120s execution time
  - *Note: Not compatible with audio due to TensorFlow model constraints*

### Smart Compatibility Filtering
- Automatically shows only compatible XAI methods based on:
  - Input type (audio vs image)
  - Model architecture (TensorFlow vs PyTorch)
  - Method requirements (CNN-specific vs model-agnostic)

### User-Friendly Interface
- Clean, professional design with minimal visual clutter
- Step-by-step workflow
- Real-time predictions with confidence scores
- Interactive parameter tuning
- Performance metrics and timing information

---

## 🛠 Technologies

### Frameworks & Libraries
- **Streamlit 1.10.0**: Web application framework
- **TensorFlow 2.6.2**: Audio classification (MobileNet)
- **PyTorch 1.9+**: Image classification (AlexNet, DenseNet)

### XAI Libraries
- **LIME 0.2.0.1**: Model-agnostic explanations
- **SHAP 0.40+**: Shapley value explanations
- **OpenCV 4.5.5**: Image processing for Grad-CAM

### Audio Processing
- **Librosa 0.9.2**: Audio feature extraction
- **Soundfile**: WAV file handling

### Visualization
- **Matplotlib 3.3.4**: Plotting and visualization
- **NumPy 1.19+**: Numerical computations
- **Pillow (PIL)**: Image manipulation

---

## 📦 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager
- ~2GB disk space for dependencies

### Step 1: Clone the Repository

```bash
git clone https://github.com/tcboris/Project_XAI_Unified_Interface
cd Unified-XAI-Platform
```

### Step 2: Create Virtual Environment (Recommended)

```bash
python -m venv env_xai
# On Windows:
env_xai\Scripts\activate
# On Linux/Mac:
source env_xai/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

**Note**: Installation may take 5-10 minutes depending on your internet connection.

### Step 4: Download Pre-trained Models

**Audio Model (MobileNet):**
- Already included in `../Deepfake-Audio-Detection-with-XAI/Streamlit/saved_model/model/`

**Image Models (AlexNet/DenseNet):**
- Will download automatically on first use via torchvision
- Approximately 500MB total

---

## 🚀 Quick Start

### Launch the Application

```bash
streamlit run Accueil.py
```

The application will open in your default browser at `http://localhost:8501`

### Basic Workflow

1. **Homepage**: Choose between Audio Analysis, Image Analysis, or Comparison
2. **Upload File**: Drag and drop or browse for your file
3. **View Prediction**: See classification results with confidence scores
4. **Generate Explanation**: Select an XAI method and view the visualization
5. **Compare Methods** (Optional): Use the Comparison page to see multiple explanations side-by-side

---

## 📖 Usage Guide

### Audio Analysis

1. Navigate to "Audio Analysis" page
2. Upload a `.wav` audio file
3. View the automatically generated MEL spectrogram
4. See prediction: **Real** or **Fake**
5. Select XAI method:
   - **LIME**: Shows which frequency-time regions influenced the decision
   - **Grad-CAM**: Highlights important areas in the spectrogram
6. Adjust parameters (optional) and generate explanation

**Supported XAI Methods for Audio:**
- ✅ LIME
- ✅ Grad-CAM
- ❌ SHAP (incompatible with variable-input TensorFlow models)

### Image Analysis

1. Navigate to "Image Analysis" page
2. Upload a chest X-ray image (`.png`, `.jpg`, `.jpeg`)
3. Select model: **AlexNet** or **DenseNet**
4. View prediction: **Benign** or **Malignant**
5. Select XAI method:
   - **LIME**: Highlights important superpixels
   - **Grad-CAM**: Shows convolutional layer activations
   - **SHAP**: Displays Shapley value attributions
6. Adjust parameters and generate explanation

**Supported XAI Methods for Images:**
- ✅ LIME
- ✅ Grad-CAM
- ✅ SHAP

### Comparison Mode

1. Navigate to "Comparison" page
2. Select input type (Audio or Image)
3. Upload your file
4. Select 2-3 XAI methods to compare
5. (Optional) Adjust advanced parameters
6. Click "Compare Selected Methods"
7. View side-by-side visualizations with performance metrics

**Benefits:**
- Compare execution times
- See different interpretations of the same prediction
- Understand strengths of each method

---

## 📁 Project Structure

```
Unified-XAI-Platform/
│
├── Accueil.py                      # Main Streamlit application
├── config.yaml                 # Configuration file
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── KNOWN_ISSUES.md            # Bug tracking and resolutions
├── TESTING_CHECKLIST.md       # End-to-end testing guide
│
├── pages/                      # Streamlit pages
│   ├── 2_Audio_Analysis.py    # Audio deepfake detection
│   ├── 3_Image_Analysis.py    # Lung cancer detection
│   ├── 4_Comparison.py        # Side-by-side XAI comparison
│   └── 5_About.py             # Documentation and info
│
├── modules/                    # Core classifiers
│   ├── audio_classifier.py    # Audio classification logic
│   └── image_classifier.py    # Image classification logic
│
├── xai_modules/               # XAI implementations
│   ├── __init__.py
│   ├── compatibility_matrix.py    # Method filtering logic
│   ├── lime_audio.py              # LIME for audio
│   ├── gradcam_audio.py           # Grad-CAM for audio
│   ├── shap_audio.py              # SHAP for audio (incompatible)
│   ├── lime_image.py              # LIME for images
│   ├── gradcam_image.py           # Grad-CAM for images
│   └── shap_image.py              # SHAP for images
│
├── assets/                    # Uploaded files and temp outputs
│
└── models/                    # Pre-trained model storage
    ├── audio/                 # MobileNet for audio
    └── image/                 # AlexNet/DenseNet for images
```

---

## 🧠 XAI Methods

### LIME (Local Interpretable Model-agnostic Explanations)

**How it works:**
1. Generates perturbed samples around the input
2. Trains a simple linear model locally
3. Identifies which regions contribute most to the prediction

**Strengths:**
- Works with any model (model-agnostic)
- Intuitive visual explanations
- Supports both audio and images

**Parameters:**
- `num_samples`: Number of perturbed samples (100-2000)
- `num_features`: Number of features to highlight (4-16)

### Grad-CAM (Gradient-weighted Class Activation Mapping)

**How it works:**
1. Computes gradients of the target class w.r.t. last convolutional layer
2. Weights feature maps by gradient importance
3. Creates a heatmap showing spatial importance

**Strengths:**
- Very fast (~1-2 seconds)
- Deterministic results
- Smooth, interpretable heatmaps

**Parameters:**
- `alpha`: Overlay transparency (0.0-1.0)

**Requirements:**
- Only works with CNN-based models

### SHAP (SHapley Additive exPlanations)

**How it works:**
1. Computes Shapley values from game theory
2. Fairly distributes prediction credit to each feature
3. Provides theoretical guarantees

**Strengths:**
- Theoretically grounded
- Comprehensive feature attribution
- High interpretability

**Parameters:**
- `background_samples`: Reference dataset size (10-100)

**Limitations:**
- Computationally expensive (~60-120s)
- Only compatible with image analysis (PyTorch models)

---

## ⚠️ Known Limitations

### Compatibility Issues
- **SHAP for Audio**: Not supported due to TensorFlow model with variable input shapes
  - Error: `TypeError: 'NoneType' object cannot be interpreted as an integer`
  - Resolution: Use LIME or Grad-CAM for audio explanations

### Performance
- **SHAP execution time**: Can take 60-120 seconds for image analysis
- **LIME sampling**: Higher `num_samples` improves accuracy but increases time

### Model Constraints
- **Audio models**: Only MobileNet supported
- **Image models**: AlexNet and DenseNet121 only
- **Input formats**: 
  - Audio: WAV only (MP3 not supported)
  - Images: PNG, JPG, JPEG only

### Streamlit Version
- Platform tested with Streamlit 1.10.0
- Some newer Streamlit features (st.tabs, st.divider) not available
- Workarounds implemented for compatibility

---

## 🤖 AI Usage Statement

This project was developed with the assistance of **Generative AI tools**, including but not limited to **GitHub Copilot** and **ChatGPT**. These tools were utilized throughout the development process in the following ways:

### Code Development

- **Code Refactoring and Optimization**: AI tools helped restructure the original standalone repositories into a cohesive modular platform. This included organizing the codebase into distinct `modules` for classification and `xai_modules` for explainability logic to improve maintainability.
- **Implementation Assistance**: Generated boilerplate code for Streamlit interface components and suggested implementation patterns for unifying the execution of TensorFlow (Audio) and PyTorch (Image) models within a single session.

### Documentation

- **Documentation Writing**: AI tools assisted in creating clear, comprehensive documentation, including this README file, setup instructions for the virtual environment, and the documentation of known limitations regarding SHAP compatibility.

### Debugging and Troubleshooting

- **Error Resolution**: AI tools helped identify and resolve specific integration bugs, such as diagnosing the `TypeError` encountered when applying SHAP to variable-input TensorFlow models and suggesting the implementation of compatibility filtering.
- **Library Compatibility**: Assistance was provided in resolving dependency conflicts between the different versions of libraries required for audio processing (Librosa) and visualization (Matplotlib).

### Design and Architecture

- **UI/UX Design Suggestions**: AI tools contributed to the user interface design by recommending the step-by-step workflow structure and the layout for the "Comparison" page to effectively display side-by-side visualizations.
- **Visual Hierarchy**: Suggestions were implemented to minimize visual clutter and present confidence scores and prediction metrics clearly to the user.

### Ethical Considerations

While AI tools significantly accelerated development, all generated code was:
- **Reviewed and Validated**: Human developers manually verified the correctness of the XAI visualizations (LIME, Grad-CAM) to ensure they accurately reflected model behavior.
- **Tested Thoroughly**: The integration was tested against the project's testing checklist to ensure the platform functions correctly across both audio and image modalities.
- **Customized and Adapted**: The code was adapted to handle the specific constraints of the pre-trained MobileNet and AlexNet/DenseNet models used in this project.

The final implementation reflects a collaborative effort between human expertise and AI assistance, ensuring quality, reliability, and interpretability.

---

## 👥 Contributors

- **TD Group**: DIA 3 - ESILV A5
- **Team Members**: Chloé DE WILDE, Romain PAUPE, Charles PERIER, Antoine RICHARD & Thomas VALESI
- **Original Audio Repository**: https://github.com/Guri10/Deepfake-Audio-Detection-with-XAI
- **Original Image Repository**: https://github.com/schaudhuri16/LungCancerDetection

