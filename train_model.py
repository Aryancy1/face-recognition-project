import os
import cv2
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.utils import to_categorical

IMG_SIZE = 128
dataset_path = "dataset"

X = []
y = []
label_map = {}
label = 0

print("Loading dataset...")

for person_name in os.listdir(dataset_path):

    person_folder = os.path.join(dataset_path, person_name)

    if os.path.isdir(person_folder):

        label_map[label] = person_name

        for image_name in os.listdir(person_folder):

            image_path = os.path.join(person_folder, image_name)

            image = cv2.imread(image_path)

            if image is None:
                continue

            image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))

            X.append(image)
            y.append(label)

        print(f"Loaded {person_name}")
        label += 1

X = np.array(X) / 255.0
y = to_categorical(y)

print("Total images:", len(X))

# Build CNN model
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(128,128,3)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),

    Dense(128, activation='relu'),

    Dense(len(label_map), activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("Training model...")

model.fit(X, y, epochs=15, batch_size=4)

model.save("face_model.h5")

print("Training complete")
print("Labels:", label_map)
