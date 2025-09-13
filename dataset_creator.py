import cv2
import sqlite3

# Load Haarcascade for face detection
faceDetect = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
cam = cv2.VideoCapture(0)

# Function to create Students table if not exists
def create_table():
    conn = sqlite3.connect("database.db.sql")
    conn.execute('''
    CREATE TABLE IF NOT EXISTS Students (
        Id INTEGER PRIMARY KEY,
        Name TEXT NOT NULL,
        Age INTEGER
    );
    ''')
    conn.commit()
    conn.close()

# Function to insert or update record
def insert_or_update(Id, Name, age):
    conn = sqlite3.connect("database.db.sql")
    cmd = "SELECT * FROM Students WHERE Id=?"
    cursor = conn.execute(cmd, (Id,))
    isRecordExist = 0
    for row in cursor:
        isRecordExist = 1
    if isRecordExist == 1:
        conn.execute("UPDATE Students SET Name=?, Age=? WHERE Id=?", (Name, age, Id))
    else:
        conn.execute("INSERT INTO Students(Id, Name, Age) VALUES(?,?,?)", (Id, Name, age))
    conn.commit()
    conn.close()

# -------- Main Code --------

# Ensure table exists
create_table()

# Take user input
Id = input('Enter User Id: ')
Name = input('Enter User Name: ')
age = input('Enter User Age: ')

# Save user details into database
insert_or_update(Id, Name, age)

# Start face detection & dataset creation
sampleNum = 0
while True:
    ret, img = cam.read()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = faceDetect.detectMultiScale(gray, 1.3, 5)
    for (x, y, w, h) in faces:
        sampleNum += 1
        # Save face image into dataset folder
        cv2.imwrite("dataset/user." + str(Id) + "." + str(sampleNum) + ".jpg", gray[y:y+h, x:x+w])
        cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.waitKey(100)  # delay time
    cv2.imshow("Face", img)
    cv2.waitKey(1)
    if sampleNum > 20:  # collect 20 samples
        break

cam.release()
cv2.destroyAllWindows()
