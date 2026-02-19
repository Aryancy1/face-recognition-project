import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load model
model = load_model("face_model.h5")

# Image size
IMG_SIZE = 128

# Load test image
image = cv2.imread("dataset/aryan/img1.jpg")

# Resize image
image_resized = cv2.resize(image, (IMG_SIZE, IMG_SIZE))

# Normalize
image_array = np.array(image_resized) / 255.0

# Add batch dimension
image_array = np.expand_dims(image_array, axis=0)

# Predict
prediction = model.predict(image_array)

# Get predicted class
class_index = np.argmax(prediction)

# Label map
label_map = {
    0: "Aryan",
    1: "Unknown"
}


print("Prediction:", label_map[class_index])

# Show image
cv2.imshow("Test Image", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
