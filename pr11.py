# pr 11 Image Classification using CNN on the CIFAR-10 Dataset
# Import Libraries
import tensorflow as tf
from tensorflow.keras import datasets, layers, models
# Load CIFAR-10 Dataset
(train_images, train_labels), (test_images, test_labels) = datasets.cifar10.load_data()
# Normalize Images
train_images = train_images / 255.0
test_images = test_images / 255.0
# Class Names
class_names = ['Airplane','Automobile','Bird','Cat','Deer',
               'Dog','Frog','Horse','Ship','Truck']
# Build CNN Model
model = models.Sequential()
# First Convolution Layer
model.add(layers.Conv2D(32, (3,3), activation='relu',
                        input_shape=(32,32,3)))
# First Pooling Layer
model.add(layers.MaxPooling2D((2,2)))
# Second Convolution Layer
model.add(layers.Conv2D(64, (3,3), activation='relu'))
# Second Pooling Layer
model.add(layers.MaxPooling2D((2,2)))
# Flatten Layer
model.add(layers.Flatten())
# Dense Layer
model.add(layers.Dense(64, activation='relu'))
# Output Layer
model.add(layers.Dense(10, activation='softmax'))
# Compile Model
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])
# Train Model
model.fit(train_images,
          train_labels,
          epochs=10)
# Evaluate Model
loss, accuracy = model.evaluate(test_images, test_labels)
print("Test Accuracy:", accuracy)