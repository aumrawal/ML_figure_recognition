# MNIST Digit Classification Project

This project builds, trains, and evaluates a Deep Neural Network (DNN) using TensorFlow and the MNIST handwritten digits dataset. It also explores prediction performance on inverted images and visualizes training metrics, confusion matrices, and weight distributions.

## 📌 Features
- Loads and preprocesses the MNIST dataset  
- Normalizes and reshapes images for training  
- Builds a multi-layer DNN using Keras  
- Trains and evaluates the model  
- Visualizes:
  - Training & validation accuracy  
  - Training & validation loss  
  - Confusion matrix  
  - Weight distributions before & after training  
- Saves and reloads trained models  
- Tests model performance on inverted images  
- Predicts values from new input images  

## 📂 Project Structure
```
main.py               # Main training + evaluation script
Data.py               # Dataset preprocessing (if used)
Building_DNN.py       # Neural network architecture (if used)
Training the model.py # Training helper script (if used)
keras_mnist.keras     # Saved trained model
sample_image7.png     # Image for prediction demo
```

## 🚀 Workflow Summary

### 1. Load MNIST Dataset
```python
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
```

### 2. Visualize Data
```python
plt.imshow(x_test[0], cmap='grey')
```

### 3. Normalize & Reshape
- Normalized to range `[0,1]`
- Flattened to `784`-element vectors

### 4. One-Hot Encode Labels
```python
y_train_cat = tf.keras.utils.to_categorical(y_train, 10)
```

### 5. Build Model
Three-layer fully connected network:
```
Dense(256, gelu)
Dense(256, gelu)
Dense(10, softmax)
```

### 6. Train Model
```python
model.fit(..., epochs=100)
```

### 7. Visualize Results
- Accuracy & loss curves  
- Confusion matrix  
- Weight distributions  

### 8. Save/Reload Model
```python
model.save('keras_mnist.keras')
```

### 9. Predict New Images
Handles normal and inverted images.

---

## 📦 Requirements
Install needed libraries:
```bash
pip install tensorflow numpy matplotlib seaborn
```

---

## 🏁 Notes
This is a full ML workflow including:
- Data preparation  
- Model design  
- Evaluation  
- Visualization  
- Handling adversarial/inverted data  

You may extend using:
- Convolutional Neural Networks  
- Data augmentation  
- Advanced metrics  
