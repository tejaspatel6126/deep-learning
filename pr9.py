#pr9
import tensorflow as tf
from tensorflow.keras import datasets, layers, models
import numpy as np


# Step 1: Load MNIST Dataset
(train_images, train_labels), (test_images, test_labels) = datasets.mnist.load_data()


# Step 2: Normalize Images
train_images = train_images / 255.0
test_images = test_images / 255.0


# Step 3: Reshape Images for CNN
train_images = train_images.reshape((60000, 28, 28, 1))
test_images = test_images.reshape((10000, 28, 28, 1))


# Step 4: Create CNN Model
model = models.Sequential([

    # Input Layer
    layers.Input(shape=(28, 28, 1)),

    # Convolution Layer
    layers.Conv2D(32, (3,3), activation='relu'),

    # Pooling Layer
    layers.MaxPooling2D((2,2)),

    # Second Convolution Layer
    layers.Conv2D(64, (3,3), activation='relu'),

    # Second Pooling Layer
    layers.MaxPooling2D((2,2)),

    # Convert 2D features into 1D
    layers.Flatten(),

    # Hidden Layer
    layers.Dense(64, activation='relu'),

    # Output Layer (0-9 digits)
    layers.Dense(10, activation='softmax')
])


# Step 5: Compile Model
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)


# Display Model Structure
model.summary()


# Step 6: Train Model
model.fit(
    train_images,
    train_labels,
    epochs=5
)


# Step 7: Predict Test Images
predictions = model.predict(test_images)


# Convert Probability to Class Label
predicted_labels = np.argmax(predictions, axis=1)


# Step 8: Evaluate Model
loss, accuracy = model.evaluate(
    test_images,
    test_labels
)


# Display Results
print("Prediction Accuracy:", accuracy)

print("\nActual Label:", test_labels[0])
print("Predicted Label:", predicted_labels[0])