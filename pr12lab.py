# PR 12
# Data Augmentation on CIFAR-10 Dataset

# Is practical me hum image ki:
# 1. Shape/Position
# 2. Rotation
# 3. Color
# ko randomly change karke new images generate karenge.


# TensorFlow import kar rahe hain
# TensorFlow ka use dataset aur data augmentation ke liye hoga
import tensorflow as tf

# Matplotlib import kar rahe hain
# Images ko display karne ke liye use hoga
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. LOAD CIFAR-10 DATASET
# --------------------------------------------------

# CIFAR-10 dataset load kar rahe hain
#
# x_train = training images
# y_train = training labels
# x_test  = testing images
# y_test  = testing labels
(x_train, y_train), (x_test, y_test) = \
    tf.keras.datasets.cifar10.load_data()


# Training images ka shape print karta hai
# Normally output: (50000, 32, 32, 3)
#
# 50000 = total training images
# 32x32  = image height and width
# 3      = RGB color channels
print("Training images:", x_train.shape)


# Testing images ka shape print karta hai
# Normally output: (10000, 32, 32, 3)
print("Testing images:", x_test.shape)


# --------------------------------------------------
# 2. CREATE DATA AUGMENTATION LAYER
# --------------------------------------------------

# Sequential ka use karke multiple augmentation
# operations ko ek pipeline me arrange kar rahe hain
data_augmentation = tf.keras.Sequential([


    # ----------------------------------------------
    # SHAPE / POSITION AUGMENTATION
    # ----------------------------------------------

    # Image ko randomly left-right flip karta hai
    # Example:
    # Original →  🐱 →
    # Flip     →  ← 🐱
    tf.keras.layers.RandomFlip("horizontal"),


    # Image ko randomly zoom karta hai
    # 0.2 = approximately 20% zoom range
    tf.keras.layers.RandomZoom(0.2),


    # Image ko randomly horizontal aur vertical direction
    # me move/shift karta hai
    #
    # 0.1 = horizontal movement
    # 0.1 = vertical movement
    tf.keras.layers.RandomTranslation(0.1, 0.1),


    # ----------------------------------------------
    # ROTATION AUGMENTATION
    # ----------------------------------------------

    # Image ko randomly rotate karta hai
    # 0.2 rotation factor hai
    tf.keras.layers.RandomRotation(0.2),


    # ----------------------------------------------
    # COLOR AUGMENTATION
    # ----------------------------------------------

    # Image ko randomly bright ya dark karta hai
    # 0.2 brightness adjustment range hai
    tf.keras.layers.RandomBrightness(0.2),


    # Image ke contrast ko randomly change karta hai
    # Isse light aur dark areas ka difference change hota hai
    tf.keras.layers.RandomContrast(0.2)

])


# --------------------------------------------------
# 3. SELECT ONE IMAGE
# --------------------------------------------------

# Training dataset ki first image select kar rahe hain
# x_train[0] = first image
image = x_train[0]


# --------------------------------------------------
# 4. CREATE DISPLAY AREA
# --------------------------------------------------

# Images ko display karne ke liye figure create kar rahe hain
# figsize=(10,8) figure ki width aur height set karta hai
plt.figure(figsize=(10, 8))


# --------------------------------------------------
# 5. GENERATE AUGMENTED IMAGES
# --------------------------------------------------

# Loop 9 times chalega
# Har baar image par random augmentation apply hogi
for i in range(9):


    # Selected image ko augmentation pipeline me bhejte hain
    augmented_image = data_augmentation(

        # expand_dims image me batch dimension add karta hai
        #
        # Original:
        # (32, 32, 3)
        #
        # After expand_dims:
        # (1, 32, 32, 3)
        #
        # 1 ka matlab = one image
        tf.expand_dims(image, 0),

        # training=True ka matlab:
        # random augmentation apply karo
        training=True
    )


    # ----------------------------------------------
    # 6. CREATE 3 × 3 GRID
    # ----------------------------------------------

    # Screen ko 3 rows aur 3 columns me divide karta hai
    #
    # i + 1:
    # i=0 → position 1
    # i=1 → position 2
    # ...
    # i=8 → position 9
    plt.subplot(3, 3, i + 1)


    # ----------------------------------------------
    # 7. KEEP PIXEL VALUES 0-255
    # ----------------------------------------------

    # Augmentation ke baad kuch pixel values
    # 0 se kam ya 255 se zyada ho sakti hain.
    #
    # clip_by_value un values ko 0-255 ke range me rakhta hai.
    display_image = tf.clip_by_value(
        augmented_image[0],
        0,
        255
    )


    # ----------------------------------------------
    # 8. DISPLAY IMAGE
    # ----------------------------------------------

    # Tensor ko NumPy array me convert karta hai
    # aur uint8 format me image display karta hai
    plt.imshow(
        display_image.numpy().astype("uint8")
    )


    # X-axis aur Y-axis ko hide karta hai
    plt.axis("off")


    # Har image ke upar "Augmented" title show karta hai
    plt.title("Augmented")


# --------------------------------------------------
# 9. ADJUST SPACING
# --------------------------------------------------

# Images ke beech proper spacing automatically set karta hai
plt.tight_layout()
88

# Final 9 augmented images ko screen par display karta hai
plt.show()