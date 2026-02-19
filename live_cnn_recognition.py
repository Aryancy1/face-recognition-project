import cv2
import numpy as np
from tensorflow.keras.models import load_model

from datetime import datetime
import os
def mark_attendance(name):

    if name == "Unknown":
        return

    file_path = "attendance.csv"

    if not os.path.exists(file_path):
        with open(file_path, "w") as f:
            f.write("Name,Date,Time\n")

    with open(file_path, "r+") as f:

        lines = f.readlines()

        now = datetime.now()
        date = now.strftime("%d-%m-%Y")
        time = now.strftime("%H:%M:%S")

        already_marked = False

        for line in lines:
            entry = line.strip().split(",")

            if len(entry) >= 2:
                if entry[0] == name and entry[1] == date:
                    already_marked = True
                    break

        if not already_marked:
            f.write(f"\n{name},{date},{time}")


# Load trained model
model = load_model("face_model.h5")

IMG_SIZE = 128

label_map = {
    0: "Aryan",
    1: "Unknown"
}

# Load face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5
    )

    for (x, y, w, h) in faces:

        # Crop face
        face = frame[y:y+h, x:x+w]

        # Resize
        face_resized = cv2.resize(face, (IMG_SIZE, IMG_SIZE))

        # Normalize
        face_array = np.array(face_resized) / 255.0
        face_array = np.expand_dims(face_array, axis=0)

        prediction = model.predict(face_array, verbose=0)

        confidence = np.max(prediction)
        class_index = np.argmax(prediction)

        confidence_percent = confidence * 100

        # Threshold
        THRESHOLD = 90

        if confidence_percent >= THRESHOLD and label_map[class_index] == "Aryan":
            name = label_map[class_index]
            display_text = f"{name} ({confidence_percent:.2f}%)"
            mark_attendance(name)
            color = (0,255,0)
        else:
            name = "Unknown"
            display_text = f"Unknown ({confidence_percent:.2f}%)"
            color = (0,0,255)

        # Draw rectangle
        cv2.rectangle(frame, (x,y), (x+w,y+h), color, 2)

        # Display name + confidence
        cv2.putText(frame, display_text, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    color,
                    2)


    cv2.imshow("Live CNN Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
