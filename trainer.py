import os
import cv2
import numpy as np
from PIL import Image

# Create recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()
path = "dataset"

def get_images_with_id(path):
    image_paths = [os.path.join(path, f) for f in os.listdir(path)]
    faces = []
    ids = []
    for single_image_path in image_paths:
        faceImg = Image.open(single_image_path).convert('L')  # convert to grayscale
        faceNp = np.array(faceImg, np.uint8)
        Id = int(os.path.split(single_image_path)[-1].split(".")[1])
        print("Training on ID:", Id)
        faces.append(faceNp)
        ids.append(Id)
        cv2.imshow("Training", faceNp)
        cv2.waitKey(10)
    return np.array(ids), faces

ids, faces = get_images_with_id(path)
recognizer.train(faces, ids)
# Ensure "recognizer" folder exists
if not os.path.exists("recognizer"):
    os.makedirs("recognizer")
recognizer.save("recognizer/trainingdata.yml")
cv2.destroyAllWindows()
