# 3D-Sign-Language-Engine
A real-time AI pipeline that translates text and spatial coordinates into 3D sign language animations using LSTMs, MediaPipe, and WebGL
# End-to-End AI Sign Language Translator

## 📌 Project Overview
This project is a real-time, end-to-end Machine Learning architecture designed to bridge communication gaps by translating English/Hindi input into 3D Sign Language animations. 

By leveraging computer vision and sequential deep learning, the pipeline extracts multi-dimensional spatial coordinates from video feeds and classifies them using a Long Short-Term Memory (LSTM) neural network. The categorical output is then dynamically rendered into a 3D WebGL hand model via a custom Streamlit microservice.

## 🏗️ System Architecture & Data Pipeline
The application is built on a split-server architecture, isolating the heavy mathematical computations from the frontend rendering engine.

1. **Spatial Extraction (Computer Vision):** Utilizes **MediaPipe** and **OpenCV** to map raw video frames into structured coordinate matrices.
2. **Sequence Classification (NLP/Deep Learning):** A highly optimized **TensorFlow/Keras LSTM** network processes the temporal sequences to predict target vocabulary.
3. **Frontend Rendering:** A **Streamlit** dashboard acts as the primary interface, bridging the Python backend with a **Three.js (WebGL)** 3D rendering environment for live visual output.

## 🛠️ Tech Stack
* **Languages:** Python, JavaScript
* **Deep Learning:** TensorFlow, Keras (LSTM)
* **Computer Vision:** OpenCV, MediaPipe
* **Web Frameworks:** Streamlit, Three.js, HTML5/WebGL
* **Data Processing:** NumPy, Pandas

## 🚀 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/YOUR_GITHUB_USERNAME/YOUR_REPO_NAME.git](https://github.com/YOUR_GITHUB_USERNAME/YOUR_REPO_NAME.git)
   cd YOUR_REPO_NAME
