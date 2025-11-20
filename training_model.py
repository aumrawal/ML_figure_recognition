
# training the model and saving metrics in history
from Data import load_data
from Building_DNN import build_model

def train(model, epochs=100, batch_size=600):
    (x_train, y_train_cat), (x_test, y_test_cat) = load_data()
    
    history = model.fit(x_train, y_train_cat, validation_data=(x_test, y_test_cat), verbose=2,
          batch_size = batch_size, epochs = epochs)
    
    test_loss, test_acc = model.evaluate(x_test, y_test_cat, verbose=0)
    print(f"Test accuracy: {test_acc:.4f}")
    print(f"Test loss: {test_loss:.4f}")
      
    return model, history

# def weights(epochs=100, batch_size=600) :
    (x_train, y_train_cat), (x_test, y_test_cat) = load_data()
    model = build_model()
    model.build(input_shape=x_train.shape[1])
      
    weights_before_training = model.layers[0].get_weights()[0].copy()
    weights_before_training.resize(200704)
    
    model.fit(x_train, y_train_cat, validation_data=(x_test, y_test_cat), verbose=2,
          batch_size = batch_size, epochs = epochs)
    
    weights_after_training = model.layers[0].get_weights()[0].copy()
    weights_after_training.resize(200704)
    
    return weights_before_training, weights_after_training
    


## Now take a copy of the weights in the first hidden layer _after_ training on data
if __name__ == "__main__":
    # Only runs if you do: python training_dnn.py
    train()