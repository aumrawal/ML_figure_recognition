from Data import load_x_test, load_y_test
from Building_DNN import build_model
from training_model import train
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import load_img, img_to_array
import seaborn as sns
from matplotlib.colors import LogNorm


def main():
#     model = build_model() #returns compiled model without input shape
#     x_test = load_x_test() # loads only x_test data
    
#     model.build(input_shape=(1,x_test.shape[1])) # build model with input shape but untrained
#     model.summary()

#     weights_before_training = model.layers[0].get_weights()[0].copy()
#     weights_before_training.resize(200704) #28*28*256 = 200704 (doesnt include biases)


#     model, history = train(model=model) #trains model and returns trained model and history object

#     weights_after_training = model.layers[0].get_weights()[0].copy()
#     weights_after_training.resize(200704)

#     accuracy_training = history.history['accuracy']
#     accuracy_test = history.history['val_accuracy']


#     training_loss = history.history['loss']
#     test_loss = history.history['val_loss']
    
#     # Plotting training and test accuracy and loss
#     fig, ax = plt.subplots(1,2)
#     # Left: accuracy vs val_accuracy
#     ax[0].plot(accuracy_training, label='Train')
#     ax[0].plot(accuracy_test, label='Validation')
#     ax[0].set_xlabel('Epoch')
#     ax[0].set_ylabel('Accuracy')
#     ax[0].legend()

#     # Right: training loss vs val_loss
#     ax[1].plot(training_loss, label='Train')
#     ax[1].plot(test_loss, label='Validation')
#     ax[1].set_xlabel('Epoch')
#     ax[1].set_ylabel('Loss')
#     ax[1].legend()
#     plt.tight_layout()
#     fig.savefig('training_validation_accuracy_loss.png')
#     plt.show()

#     # Training vs Test accuracy plot
#     fig = plt.figure()
#     plt.plot(accuracy_training, accuracy_test)
#     plt.title('Training vs Test Accuracy')
#     plt.ylabel('Test Accuracy')
#     plt.xlabel('Training Accuracy')
#     fig.savefig('Training_vs_Test_Accuracy.png')
#     plt.show()

#     #Weights distribution before and after training:# %%
#     fig, ax = plt.subplots()
#     ax.hist(weights_after_training, alpha=0.5, label='After Training')
#     ax.hist(weights_before_training, alpha=0.5, label='Before Training')
#     ax.set_yscale('log')
#     ax.legend()
#     fig.savefig('Weights_Distribution_Before_After_Training.png')
#     plt.show()

    
    

#     output = model.predict(x_test[15:16])   #Predicting the 16th value from the test set (returns array of shape (1,10) )
# # Bar graph to show the predicted value %%
#     output = output.flatten() # converting 2D array to 1D array of (10,)
#     classes = np.arange(len(output))
#     fig, ax = plt.subplots(2, 1)
#     ax[0].imshow(tf.reshape(x_test[15:16], (28, 28)), cmap='gray')
#     ax[1].bar(classes, output)
#     ax[1].set_xticks(classes)  # Corrected this line
#     fig.text(0.5, 0.02, f'Predicted Digit: {np.argmax(output)}', ha='center', fontsize=12)
#     fig.savefig('Predicted_Value_Distribution.png')
#     plt.show()
    
#     # Numerical predicted value:
    
    

#     # Constructing a confusion matrix
#     predictions = model.predict(x_test)
#     pred_ref = []
#     for i, row in enumerate(predictions):
#         pred_ref.append(np.argmax(predictions[i]))
#         #pred_ref = np.argmax(pred)
# ## FINISH ME ##
#     #pip install seaborn
#     # Create the confusion matrix
#     y_test = load_y_test()
#     confusion_matrix = tf.math.confusion_matrix(y_test, pred_ref) ## FINISH ME ## )
#  # Plot the confusion matrix using a heatmap
#     sns.heatmap(confusion_matrix, annot=False, cmap='Blues', norm=LogNorm())
#     plt.title('Confusion Matrix')
#     plt.xlabel('Predicted Label')
#     plt.ylabel('True Label')
#     plt.savefig('Confusion_Matrix.png')
#     plt.show()


   
#     #Saving the model to disk
    
#     model_path = './keras_mnist.keras'
#     model.save(model_path)
#     print('Saved trained model at %s ' % model_path)

    #Loading the model from disk
    nu_model = load_model('./keras_mnist.keras')
    nu_model.summary()
    n_classes = 10 # we know there are 10 classes (digits 0 to 9)

    # Builduing inverted data 
    (x_new_train, y_new_train), (x_new_test, y_new_test) =  tf.keras.datasets.mnist.load_data()# FINISH ME #
    x_new_train = 255 - x_new_train
    x_new_test = 255 - x_new_test
    x_new_train = x_new_train.astype('float32')
    x_new_test = x_new_test.astype('float32')
    x_new_train /= 255
    x_new_test /= 255
    x_new_train = tf.reshape(x_new_train, (60000, 28*28))
    x_new_test =  tf.reshape(x_new_test, (10000, 28*28))
    y_new_train_cat = tf.keras.utils.to_categorical(y_new_train, n_classes)
    y_new_test_cat = tf.keras.utils.to_categorical(y_new_test, n_classes) #

    new_history = nu_model.fit(x_new_train, y_new_train_cat, validation_data=(x_new_test, y_new_test_cat), verbose=2,
        batch_size=600, epochs=100)
    

    accuracy_training2 = new_history.history['accuracy']
    accuracy_test2 = new_history.history['val_accuracy']

    # plotting the metrics
    fig = plt.figure()
    plt.plot(accuracy_training2)
    plt.plot(accuracy_test2)
    plt.title('model accuracy')
    plt.ylabel('accuracy')
    plt.xlabel('epoch')
    plt.legend(['train', 'validation'], loc='lower right')

    fig.savefig('Inverted_Model_Accuracy.png')
    plt.show()
    
    # loading inverted image
    def load_image(filename, invert=False):
        
        img = load_img(filename, target_size=(28, 28), color_mode='grayscale')
        # convert to array
        img = img_to_array(img)
        if invert:
            img = 255 - img
            img = img.astype('float32')
            img /= 255
            img = tf.reshape(img, (1, 28*28))
       
        else :
            img = img.astype('float32')
            img /= 255
            img = tf.reshape(img, (1, 28*28))
        
        return img

    inv_predictions = nu_model.predict(x_new_test)
    inv_pred_ref = np.argmax(inv_predictions, axis=1)
    inv_confusion_matrix = tf.math.confusion_matrix(y_new_test, inv_pred_ref) ## FINISH ME ## )
    # Plot the confusion matrix using a heatmap
    sns.heatmap(inv_confusion_matrix, annot=False, cmap='Blues', norm=LogNorm())
    plt.title('Confusion Matrix for Inverted Images')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.savefig('Inverted_Confusion_Matrix.png')
    plt.show()

    def predict_inverted_image(filename):
        Figure = filename
        img = load_image(Figure, invert=True)
        predict_value = nu_model.predict(img)
        predict_value_digit = np.argmax(predict_value)
        print('Prediction: {}'.format(predict_value_digit))

        fig = plt.figure()
        plt.subplot(2,1,1)
        plt.imshow(mpimg.imread(Figure), cmap='gray', interpolation='none')
        plt.title("Sample File")
        plt.xticks([])
        plt.yticks([])
        plt.subplot(2,1,2)
        plt.bar(np.arange(10), predict_value[0])
        ## FINISH ME ##
        ## WANT TO PLOT DISTRIBUTION OF PREDICTIONS ##
        plt.yscale('log')
        fig.text(0.5, 0.02, f'Predicted Digit: {predict_value_digit}' , ha='center', fontsize=12)
        plt.title("Inverted Predicted Value Distribution")
        fig.savefig('Inverted_Predicted_Value_Distribution.png')
        plt.show()


    #New model is now predicting inverse image accurately
    predict_inverted_image('sample_img7.png')

if __name__ == "__main__":
    main()





# # %% Making Predictions with New Data
# # load and prepare the image
    

# weights_before_training = model.layers[0].get_weights()[0].copy()
# weights_before_training.resize(200704)


# # training the model and saving metrics in histor
# history = model.fit(x_train, y_train_cat, validation_data=(x_test, y_test_cat), verbose=2,
#     batch_size=600, epochs=100)

# ## Now take a copy of the weights in the first hidden layer _after_ training on data
# weights_after_training = model.layers[0].get_weights()[0].copy()
# weights_after_training.resize(200704)


# #Predicting the values from the test set




        
    
# # Model fails to predict inverted images 75% of the time
# #Train the model with inverted images to improve performance

# # x_test_inverted = 1 - x_test
# # y_test_inverted = y_test_cat
# # x_train_inverted = 1 - x_train
# # y_train_inverted = y_train_cat

# # model.fit(x_train_inverted, y_train_inverted, validation_data=(x_test_inverted, y_test_inverted), verbose=2,
# #     batch_size=600, epochs=100)

# #Weights distribution before and after training:# %%
# weights_before_training = model.layers[0].get_weights()[0].copy()
# weights_before_training.resize(200704)



# # Builduing inverted data 
# (x_new_train, y_new_train), (x_new_test, y_new_test) =  tf.keras.datasets.mnist.load_data()# FINISH ME #
# x_new_train = 255 - x_new_train
# x_new_test = 255 - x_new_test
# x_new_train = x_new_train.astype('float32')
# x_new_test = x_new_test.astype('float32')
# x_new_train /= 255
# x_new_test /= 255
# x_new_train = tf.reshape(x_new_train, (60000, 28*28))
# x_new_test =  tf.reshape(x_new_test, (10000, 28*28))
# y_new_train_cat = tf.keras.utils.to_categorical(y_new_train, n_classes)
# y_new_test_cat = tf.keras.utils.to_categorical(y_new_test, n_classes) #

# new_history = nu_model.fit(x_new_train, y_new_train_cat, validation_data=(x_new_test, y_new_test_cat), verbose=2,
#     batch_size=600, epochs=100)
# # %%loading inverted image
# def load_image(filename, invert=False):
#     # load the image
#     #img = load_img(filename, target_size=(28, 28), color_mode='grayscale')
#     img = load_img(filename, target_size=(28, 28), color_mode='grayscale')
#     # convert to array
#     img = img_to_array(img)
#     if invert:
#         img = 255 - img
#         img = img.astype('float32')
#         img /= 255
#         img = tf.reshape(img, (1, 28*28))
#     ## FINISH ME ##
#     ## NEED TO RESIZE AND NORMALIZE INPUT FOR MODEL ## 
#     else :
#         img = img.astype('float32')
#         img /= 255
#         img = tf.reshape(img, (1, 28*28))
    
#     return img




# def predict_inverted_image(filename):
#     Figure = filename
#     img = load_image(Figure)
#     predict_value = nu_model.predict(img)
#     predict_value_digit = np.argmax(predict_value)
#     print('Prediction: {}'.format(predict_value_digit))

#     fig = plt.figure()
#     plt.subplot(2,1,1)
#     plt.imshow(mpimg.imread(Figure), cmap='gray', interpolation='none')
#     plt.title("Sample File")
#     plt.xticks([])
#     plt.yticks([])
#     plt.subplot(2,1,2)
#     plt.bar(np.arange(10), predict_value[0])
#     ## FINISH ME ##
#     ## WANT TO PLOT DISTRIBUTION OF PREDICTIONS ##
#     plt.yscale('log')
#     plt.title("Predicted Value Distribution")
#     plt.show()


# #New model is not predicting inverse image accurately
# predict_inverted_image('sample_image7.png')