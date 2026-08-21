#pr17: Image Resizing and Normalization using OpenCV

import cv2
import numpy as np
from google.colab import files
from google.colab.patches import cv2_imshow

# Upload image at runtime
print("Please upload an image:")
uploaded = files.upload()

# Get uploaded image name
filename = next(iter(uploaded))

# Read image
image = cv2.imread(filename)

# Check if image is loaded
if image is None:
    print("Error: Could not read the image.")
else:
    # Resize image to 128 x 128
    resized_image = cv2.resize(image, (128, 128))

    # Normalize pixel values from 0-255 to 0-1
    normalized_image = resized_image / 255.0

    # Display original image
    print("\nOriginal Image:")
    cv2_imshow(image)

    # Display resized image
    print("Resized Image (128 x 128):")
    cv2_imshow(resized_image)

    # Display information
    print("Original Shape:", image.shape)
    print("Resized Shape:", resized_image.shape)
    print("Minimum pixel value:", normalized_image.min())
    print("Maximum pixel value:", normalized_image.max())