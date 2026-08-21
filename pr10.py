# pr 10 Import Libraries
import tensorflow as tf
from tensorflow.keras import datasets, layers, models
import matplotlib.pyplot as plt
# Load MNIST Dataset
(train_images, train_labels), (test_images, test_labels) = datasets.mnist.load_data()
# Normalize Images
train_images = train_images / 255.0
test_images = test_images / 255.0
# Reshape Images (28 x 28 x 1)
train_images = train_images.reshape((60000, 28, 28, 1))
test_images = test_images.reshape((10000, 28, 28, 1))
# Build CNN Model
model = models.Sequential()
# Convolution Layer
model.add(layers.Conv2D(32, (3,3), activation='relu',
                       input_shape=(28,28,1)))
# Pooling Layer
model.add(layers.MaxPooling2D((2,2)))
# Second Convolution Layer
model.add(layers.Conv2D(64, (3,3), activation='relu'))
# Second Pooling Layer
model.add(layers.MaxPooling2D((2,2)))

# Flatten
model.add(layers.Flatten())
# Fully Connected Layer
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
          epochs=5)
# Test Accuracy
loss, accuracy = model.evaluate(test_images, test_labels)
print("Test Accuracy:", accuracy)
