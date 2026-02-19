import face_recognition
import cv2

# Load known image (Aryan)
known_image = face_recognition.load_image_file("dataset/aryan.jpg")
known_encoding = face_recognition.face_encodings(known_image)[0]

# Name list
known_face_encodings = [known_encoding]
known_face_names = ["Aryan"]

# Load test image (same image for now)
test_image = face_recognition.load_image_file("dataset/aryan.jpg")

# Find faces
face_locations = face_recognition.face_locations(test_image)
face_encodings = face_recognition.face_encodings(test_image, face_locations)

# Convert to OpenCV format
test_image_cv = cv2.cvtColor(test_image, cv2.COLOR_RGB2BGR)

# Check match
for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):

    matches = face_recognition.compare_faces(known_face_encodings, face_encoding)

    name = "Unknown"

    if True in matches:
        name = "Aryan"

    # Draw rectangle
    cv2.rectangle(test_image_cv, (left, top), (right, bottom), (0,255,0), 2)

    # Show name
    cv2.putText(test_image_cv, name, (left, top-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

# Show result
cv2.imshow("Face Recognition", test_image_cv)
cv2.waitKey(0)
cv2.destroyAllWindows()
