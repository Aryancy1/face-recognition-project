import cv2
from deepface import DeepFace
from datetime import datetime
import os

# Attendance function
def mark_attendance(name):

    file_path = "attendance.csv"

    if not os.path.exists(file_path):
        with open(file_path, "w") as f:
            f.write("Name,Date,Time")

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


# Load reference embedding
reference_img = "reference.jpg"

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    name = "Unknown"
    color = (0,0,255)

    for (x, y, w, h) in faces:

        # Crop only the face
        face = frame[y:y+h, x:x+w]

        try:
            result = DeepFace.verify(
                face,
                reference_img,
                model_name="Facenet",
                enforce_detection=False
            )

            if result["verified"]:
                name = "Aryan"
                color = (0,255,0)
                mark_attendance(name)

        except:
            pass

        # Draw rectangle
        cv2.rectangle(frame, (x,y), (x+w,y+h), color, 2)

        # Show name
        cv2.putText(frame, name, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    color,
                    2)

    cv2.imshow("DeepFace Recognition", frame)


    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
