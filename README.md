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

## Key Errors faced - 

- Tried to build the loaded sequential model again with input_shape = (2,784)
- Used x_test = np.asarray(x_test).astype('float32') instead of the simple x_test.astype('float32')'  {Do not trust AI}
- Incorrectly used model.build (input_shape = x_test.shape[1]), instead of "... input_shape = (1,x_test.shape[1])"
- Repeated code in load_x_test() which was already in load_data() causing major hinders in predictions
- Used incorrect python interpreter in VS code 
- Errors in creating inverted images 
- And a lot more...

## Results :

- Good accuracy for normal MNIST
- Confusion matrix shows strong classification ability 
- Better confusion matrix for inverted images (because of more training)
- Additional training improves inverted-image recognition
- The saved model loads correctly and reproduces predictions



## 📂 Project Structure
```
main.py               # Main training + evaluation script
Data.py               # Dataset preprocessing (if used)
Building_DNN.py       # Neural network architecture (if used)
training_model.py # Training helper script (if used)
keras_mnist.keras     # Saved trained model
sample_image7.png     # Image for prediction demo
Plots                 # For saved plots ("Inverted_Predicted_Value_Distribution.png" is my favourite)
```

## 🚀 Workflow Summary

### 0. Created a virtual environment  
  bash
  python3.11 -m venv .venv

### 1. Load MNIST Dataset
```python
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
```

### 2. Preprocessing data

- Normalized to range `[0,1]`
- Flattened to `784`-element vectors
```python
-y_train_cat = tf.keras.utils.to_categorical(y_train, 10)
```

### 3 Build Model
Three-layer fully connected network:
```
Dense(256, gelu)
Dense(256, gelu)
Dense(10, softmax)
```

### 4. Train Model
```python
model.fit(...,bathc_size = 600, epochs=100)
```

### 5. Visualize Results
- Accuracy & loss curves  
- Confusion matrix  
- Weight distributions  

### 6. Save/Reload Model
```python
model.save('keras_mnist.keras')
```

### 7. Predict New Images
Handles normal and inverted images.

---

## 📦 Requirements

covered in requirements.txt

---
