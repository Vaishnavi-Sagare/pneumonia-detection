# Pneumonia Detection using Explainable AI

## Introduction
This project is a mini project developed during my current semester. The objective of the project is to classify chest X-ray images as **Normal** or **Pneumonia** using deep learning and to provide a visual explanation of the model’s predictions.

The project focuses on understanding how convolutional neural networks learn features from medical images and how explainability techniques can help in interpreting model decisions.

---

## Problem Statement
Pneumonia is a lung infection that can be identified through chest X-ray images. Manual interpretation of X-rays requires expertise and time. This project explores the use of deep learning to automatically classify chest X-ray images into:
- Normal
- Pneumonia

---

## Methodology
- A **Convolutional Neural Network (CNN)** is used for image classification.
- The model is trained using **supervised learning** on labeled chest X-ray images.
- **Data augmentation** techniques such as rotation and flipping are applied to improve generalization.
- **Transfer learning** with a pre-trained DenseNet model is used to extract meaningful image features.
- The model is implemented using **TensorFlow and Keras**.

---

## Explainable AI
To understand the predictions made by the model:
- **Grad-CAM** is used to generate heatmaps that highlight the regions of the chest X-ray influencing the prediction.
- A simple visualization interface is implemented using Python to display the input image, predicted class, and corresponding heatmap.
- During development, a simulated heatmap is used in some cases only for visualization purposes.

---

## Project Files
- `Data_Setup.ipynb` – Dataset preparation, preprocessing, and experimentation
- `app.py` – Application code for prediction and visualization
- `pneumonia_data/` – Dataset directory
- `class_indices.json` – Class label mapping
- Trained model file – Saved CNN model
- `README.md` – Project documentation

---

## Results
The model is able to classify chest X-ray images into normal and pneumonia categories with reasonable accuracy. Grad-CAM visualizations provide insight into the regions of the image that influence the model’s predictions.

---

## Future Work
- Improve the quality and consistency of Grad-CAM visualizations
- Extend the project from classification to lung region segmentation
- Experiment with different CNN architectures
- Improve performance through better image preprocessing and tuning

---

## Tools and Technologies
- Python
- TensorFlow / Keras
- Jupyter Notebook
- OpenCV
- NumPy
- Matplotlib
