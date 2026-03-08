# Rock Paper Scissors Image Classification

A deep learning project to classify hand gesture images (Rock, Paper, Scissors) using a Convolutional Neural Network (CNN) built with TensorFlow and Keras.

## 🚀 Overview

This project implements a multi-class image classification model capable of distinguishing between three hand gestures. It follows a standard computer vision pipeline:
1. **Data Loading & Augmentation**: Processing 2,189 images with spatial transformations to improve model robustness.
2. **CNN Architecture**: A multi-layered convolutional stack for spatial feature extraction.
3. **Training & Evaluation**: Training with EarlyStopping and visualizing performance metrics (accuracy/loss).

## 📂 Project Structure

- `rps.ipynb`: The main notebook containing the CNN implementation and training flow.
- `data/rps-cv-images/`: Dataset containing subdirectories for `rock`, `paper`, and `scissors`.
- `sample.ipynb`: Reference notebook for general ML workflows.

## 🧠 Model Details

- **Type**: Multi-Class Classification CNN
- **Framework**: TensorFlow / Keras
- **Input Size**: 150x150 pixels (RGB)
- **Output**: 3 classes (Rock, Paper, Scissors)
- **Loss Function**: Categorical Crossentropy
- **Optimizer**: Adam

## 🛠️ Getting Started

1. Ensure you have the required dependencies installed:
   ```bash
   pip install tensorflow numpy matplotlib
   ```
2. Open `rps.ipynb` in any Jupyter environment (VS Code, JupyterLab, etc.).
3. Run all cells to train the model and see the validation results.

## 📊 Dataset

The dataset used consists of over 2,100 high-quality images of hand gestures. The data is split into 80% training and 20% validation to ensure reliable performance assessment.
