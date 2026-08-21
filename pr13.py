# PR 13
# Evaluate CNN Model using Accuracy and Loss

# TensorFlow library import kar rahe hain
import tensorflow as tf

# Graph banane ke liye Matplotlib import kar rahe hain
import matplotlib.pyplot as plt


# 1. Load CIFAR-10 Dataset

# CIFAR-10 dataset load karta hai
# x_train = training images
# y_train = training labels
# x_test  = testing images
# y_test  = testing labels
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()


# 2. Normalize Pixel Values

# Pixel values ko float32 me convert karke 255 se divide karte hain
# Isse pixel values 0-255 se 0-1 range me aa jati hain
x_train = x_train.astype("float32") / 255.0

# Test images ko bhi 0-1 range me normalize karte hain
x_test = x_test.astype("float32") / 255.0


# 3. Build CNN Model

# Sequential model banate hain
# Isme layers ek ke baad ek execute hoti hain
model = tf.keras.Sequential([

    # First Convolution Layer
    # 32 filters aur 3x3 kernel use karta hai
    # ReLU activation features ko learn karne me help karta hai
    # Input image ka size 32x32 aur 3 RGB channels hain
    tf.keras.layers.Conv2D(
        32,
        (3, 3),
        activation="relu",
        input_shape=(32, 32, 3)
    ),

    # Max Pooling image ke feature map ka size reduce karta hai
    # (2,2) window use hoti hai
    tf.keras.layers.MaxPooling2D((2, 2)),


    # Second Convolution Layer
    # 64 filters use karke more complex features learn karta hai
    tf.keras.layers.Conv2D(
        64,
        (3, 3),
        activation="relu"
    ),

    # Feature map ka size dobara reduce karta hai
    tf.keras.layers.MaxPooling2D((2, 2)),


    # Feature maps ko 1D array me convert karta hai
    tf.keras.layers.Flatten(),


    # 64 neurons wali fully connected layer
    tf.keras.layers.Dense(
        64,
        activation="relu"
    ),

    # Output layer
    # CIFAR-10 me 10 classes hain, isliye 10 neurons
    # Softmax har class ki probability calculate karta hai
    tf.keras.layers.Dense(
        10,
        activation="softmax"
    )
])


# 4. Compile Model

# Model ko training ke liye prepare/configure karte hain
model.compile(

    # Adam optimizer weights ko update karta hai
    optimizer="adam",

    # Prediction error calculate karne ke liye loss function
    loss="sparse_categorical_crossentropy",

    # Model ki accuracy calculate karega
    metrics=["accuracy"]
)


# 5. Train Model

# Model ko training images aur labels se train karte hain
history = model.fit(

    # Training images
    x_train,

    # Correct labels
    y_train,

    # Dataset ko 5 times train karega
    epochs=5,

    # Training data ka 20% validation ke liye use hoga
    validation_split=0.2
)


# 6. Evaluate Model on Test Data

# Test images par trained model ki performance check karte hain
# test_loss = prediction error
# test_accuracy = correct predictions ka percentage
test_loss, test_accuracy = model.evaluate(
    x_test,
    y_test
)


# Test loss display karta hai
print("Test Loss:", test_loss)

# Test accuracy display karta hai
print("Test Accuracy:", test_accuracy)


# 7. Plot Accuracy

# Training accuracy ko graph me show karta hai
plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

# Validation accuracy ko graph me show karta hai
plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

# X-axis ka naam
plt.xlabel("Epoch")

# Y-axis ka naam
plt.ylabel("Accuracy")

# Graph ka title
plt.title("CNN Accuracy")

# Training aur validation lines ke labels show karta hai
plt.legend()

# Accuracy graph display karta hai
plt.show()


# 8. Plot Loss

# Training loss ko graph me show karta hai
plt.plot(
    history.history["loss"],
    label="Training Loss"
)

# Validation loss ko graph me show karta hai
plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

# X-axis ka naam
plt.xlabel("Epoch")

# Y-axis ka naam
plt.ylabel("Loss")

# Graph ka title
plt.title("CNN Loss")

# Training aur validation labels show karta hai
plt.legend()

# Loss graph display karta hai
plt.show()