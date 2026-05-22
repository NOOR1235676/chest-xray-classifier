# 🫁 Chest X-Ray Classifier

An AI-powered web application that classifies chest X-ray images into **Normal**, **Pneumonia**, or **COVID-19** using a Convolutional Neural Network (CNN).

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-orange.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

---

## 🎯 Overview

This project demonstrates an end-to-end deep learning pipeline for medical image classification. Users upload a chest X-ray image and receive an AI-powered prediction along with confidence scores for all three classes.

**Built as part of the Computer Vision course (BS AI, Air University, Semester 6).**

## ✨ Features

- 🖼️ **Drag-and-drop image upload** with instant preview
- 🤖 **Real-time CNN inference** with confidence scores
- 📊 **Probability breakdown** for all three classes with visual bars
- 🎨 **Clean medical-themed UI** built with Streamlit
- ⚡ **Cached model loading** for fast subsequent predictions
- ⚠️ **Built-in medical disclaimer** for responsible use

## 📊 Model Performance

| Metric | Value |
|---|---|
| Architecture | CNN (2 Conv + 2 MaxPool + Dense) |
| Training Data | 900 X-ray images (300/class) |
| Test Accuracy | **88.33%** |
| Optimizer | Adam |
| Epochs | 10 |
| Input Size | 224 × 224 × 3 |

> Comparative analysis with classical ML (HOG + SVM achieved 93.33%) and pretrained ViT also included in the original notebook.

## 🛠️ Tech Stack

- **Backend / ML:** TensorFlow, Keras, OpenCV, NumPy
- **Frontend:** Streamlit (Python-native UI framework)
- **Image Processing:** PIL, OpenCV
- **Dataset:** COVID-19 Radiography Database (Qatar University, via Kaggle)

## 🚀 Quick Start

### Prerequisites
- Python 3.10 or higher
- pip

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/xray-classifier.git
cd xray-classifier

# 2. Create a virtual environment (recommended)
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Make sure the trained model file is present
# Place `xray_cnn_model.keras` in the project root directory

# 5. Run the app
streamlit run app.py
```

The app will open automatically in your browser at `http://localhost:8501`.

## 📁 Project Structure

```
xray-classifier/
├── app.py                    # Main Streamlit application
├── xray_cnn_model.keras      # Trained CNN model (not in repo — see Releases)
├── requirements.txt          # Python dependencies
├── .gitignore                # Git ignore rules
├── README.md                 # This file
└── assets/                   # (Optional) Sample X-ray images, screenshots
```

## 🧠 Model Training

The CNN was trained in a separate Jupyter notebook (`CV_Assignment02.ipynb`) on the COVID-19 Radiography Database. Architecture:

```
Input (224×224×3)
    ↓
Conv2D (32 filters, 3×3, ReLU) → MaxPooling2D (2×2)
    ↓
Conv2D (64 filters, 3×3, ReLU) → MaxPooling2D (2×2)
    ↓
Flatten → Dense (128, ReLU) → Dense (3, Softmax)
```

## 📸 Screenshots

> *Add screenshots of the app here after running it locally:*
> *1. Landing page*
> *2. Upload + preview*
> *3. Prediction results with confidence bars*

## ⚠️ Medical Disclaimer

This application is intended **for research and educational purposes only**. It is not a substitute for professional medical diagnosis. The model's predictions should never be used to make actual clinical decisions. Always consult a qualified radiologist or physician.

## 📚 Dataset Citation

> Rahman, T., et al. (2021). *Exploring the effect of image enhancement techniques on COVID-19 detection using chest X-ray images*. **Computers in Biology and Medicine**.
> [COVID-19 Radiography Database on Kaggle](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database)

## 🤝 Contributing

Contributions, issues, and feature requests are welcome. Open an issue first to discuss any major changes.

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

## 👨‍💻 Author

**Jawwad Hussain**
MS Artificial Intelligence • Air University, Islamabad
CEO at Spiral Lab

- [LinkedIn](https://linkedin.com/in/yourprofile)
- [GitHub](https://github.com/yourusername)
- [Portfolio](https://yourportfolio.com)

---

⭐ **If you found this project helpful, please consider giving it a star!**
