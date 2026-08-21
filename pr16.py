from google.colab import files
import cv2
from google.colab.patches import cv2_imshow

# Upload multiple color images
uploaded = files.upload()

# Process each image
for filename in uploaded.keys():

    # Read the color image
    img = cv2.imread(filename)

    if img is None:
        print("Could not read:", filename)
        continue

    # Display original image
    print("\nOriginal Image:", filename)
    cv2_imshow(img)

    # Convert color image to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Display grayscale image
    print("Grayscale Image:")
    cv2_imshow(gray)

    # Save grayscale image
    saved_name = "gray_" + filename
    cv2.imwrite(saved_name, gray)

    print("Saved as:", saved_name)