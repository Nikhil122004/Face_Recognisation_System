import cv2
import numpy as np
import sqlite3

# Load face detector
facedetect = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
cam = cv2.VideoCapture(0)

# Load trained recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("recognizer/trainingdata.yml")

# Function to get user profile from DB
def get_profile(Id):
    conn = sqlite3.connect("database.db.sql")
    cursor = conn.execute("SELECT * FROM Students WHERE Id=?", (Id,))
    profile = cursor.fetchone()
    conn.close()
    return profile

CONF_THRESHOLD = 60  # lower = stricter, adjust between 50–70

while True:
    ret, img = cam.read()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = facedetect.detectMultiScale(gray, 1.3, 5)
    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
        Id, conf = recognizer.predict(gray[y:y+h, x:x+w])

        if conf < CONF_THRESHOLD:  # ✅ good match
            profile = get_profile(Id)
            if profile is not None:
                cv2.putText(img, "Name: " + str(profile[1]), (x, y + h + 20), cv2.FONT_HERSHEY_COMPLEX, 1, (0, 255, 127), 2)
                cv2.putText(img, "Age: " + str(profile[2]), (x, y + h + 45), cv2.FONT_HERSHEY_COMPLEX, 1, (0, 255, 127), 2)
        else:  # ❌ not confident → Unknown
            cv2.putText(img, "Unknown", (x, y + h + 20), cv2.FONT_HERSHEY_COMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("Face", img)

    if cv2.waitKey(1) == ord('q'):   # quit on 'q'
        break

cam.release()
cv2.destroyAllWindows()
