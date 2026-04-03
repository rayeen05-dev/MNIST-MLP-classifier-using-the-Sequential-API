from tensorflow import keras
import tensorflow as tf 
from tensorflow.keras.models import Sequential
import pandas as pd 
import matplotlib.pyplot as plt 

fashion_mnist = keras.datasets.fashion_mnist 

(x_train_full , y_train_full) , (x_test,y_test) = fashion_mnist.load_data()

#print(x_train_full.shape)
# making a validation set + scaling the input features 
x_valid , x_train = x_train_full[:5000] / 255.0 , x_train_full[5000:] / 255.0
y_valid , y_train = y_train_full[:5000]  , y_train_full[5000:]
x_test = x_test/ 255.0 # forgot to add this at first so i got a high loss on the test set 
#we need class names to  know the names of are we going to predict 
class_names = ["t-shirt" ,"pants" , "Pullover" , "dress" , "coat" , "sandal " , "shirt","sneaker" , "bag","ankle boot"]

#print(class_names[y_train[4]])

# building the MLP with 3 hidden layers 

model = keras.Sequential([
    (keras.layers.Flatten(input_shape=[28,28])),#input layer 
    (keras.layers.Dense(300, activation="relu")),#hidden layer
    (keras.layers.Dense(100,activation="relu")),#hidden layer
    (keras.layers.Dense(50,activation="relu")),#hiden layer
    (keras.layers.Dense(10,activation="softmax")) # output layer with softmax activation for classification and 10 features because we have 10 classes 

])
"""hidden1 = model.layers[1]
#print(hidden1.name)
print(hidden1.get_weights()) # all weights are randomly generated to assure that each layer be diffrenet from the other one 

hidden2 = model.layers[2]
print(hidden2.get_weights())"""# the bias is set to 0 by default before the training starts after that it will surely change


model.compile(loss="sparse_categorical_crossentropy",
                optimizer="sgd",
                metrics=["accuracy"]
              )
history = model.fit(x=x_train, y=y_train,
          batch_size=None, epochs=30,
          verbose=1, validation_data=(x_valid,y_valid),
          steps_per_epoch=None, validation_steps=None,
          validation_batch_size=None, validation_freq=1)

#=> the model is trained and at each epoch during training keras displays the number of instances processed so far 
"""pd.DataFrame(history.history).plot(figsize=(8, 5))
plt.grid(True)
plt.gca().set_ylim(0, 1)
plt.show()"""
model.evaluate(x_test,y_test)
#accuracy: 0.8815 - loss: 0.3592  
# now time for making prediction on new instances 
x_new = x_test[:3]
y_proba = model.predict(x_new)
print(y_proba.round(2))
#got prediction of each instance with the proba on each feature 
pd.DataFrame(history.history).plot(figsize=(8, 5))
plt.grid(True)
plt.gca().set_ylim(0, 1)
plt.show()