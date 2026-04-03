# MNIST-MLP-classifier-using-the-Sequential-API


## 📌 Overview
A simple neural network implementation for classifying Fashion MNIST images using TensorFlow/Keras. This is purely an educational project for understanding deep learning fundamentals.

## 🎯 What I Learned
- Building sequential neural networks using TensorFlow/Keras
- Flattening images into vectors for dense layers
- Role of ReLU and Softmax activations
- Importance of normalization for training stability
- How cross-entropy loss works in classification
- How backpropagation updates weights
- Difference between training, validation, and test sets
- Interpreting outputs as probabilities

## 🏗️ Model Structure
Input (28×28) → Flatten → Dense(300, ReLU) → Dense(100, ReLU) → Dense(50, ReLU) → Dense(10, Softmax)

## 📊 Results
- **Test Accuracy**: ~88.15%
- **Test Loss**: ~0.3592
- **Training Epochs**: 30

## ⚠️ Important Notes
- This is NOT production-ready code
- Created for learning and experimentation only
- No optimizations or advanced techniques implemented
- Basic architecture without regularization or dropout
- No tuning or optimization techniques applied
- No regularization


---
