#pr15
from google.colab import files
import cv2
from google.colab.patches import cv2_imshow

# Upload multiple images
uploaded = files.upload()

# Process each image
for filename in uploaded.keys():

    # Read image
    img = cv2.imread(filename)

    # Check if image was read successfully
    if img is None:
        print("Could not read:", filename)
        continue

    # Display image
    print("\nOriginal Image:", filename)
    cv2_imshow(img)

    # Save image with new name image
    saved_name = "saved_" + filename
    cv2.imwrite(saved_name, img)

    print("Saved as:", saved_name)
