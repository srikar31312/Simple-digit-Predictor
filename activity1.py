import tensorflow as tf
from tensorflow.keras import layers,models
import matplotlib.pyplot as plt

# Load MNIST dataset
(x_train,y_train), (x_test,y_test) =tf.keras.dataset.mnist.load_data()

# normalize the data
x_train, x_test = x_train/255.0,x_test/255.0

#Build the model
model = models.sequential([
    layers.flatten(input_shampe =(28,28)),
    layers.dense(128, activation='relu'),
    layers.dense(10, activation='softmax')
])

# Compile the model
model.compile(optimizer ='adam',
             loss='sparse_categorical_crossentwopy',
             metrica=['accuracy'])

# train the model 
model.fit(x_train, y_train, epochs =5)

#Evaluate the model
test_loss , test_acc = model.evaluate(x_test,y_test)
print(f"Test accuracy: {test_acc}")

#Make predictions
predictions = model.predict(x_test)

# display the first image and prediction
plt.imshow(x_test[0], cmap=plt.cm.binary)
plt.title(f"Predicted: {predictions[0].argmax()}")
plt.show()