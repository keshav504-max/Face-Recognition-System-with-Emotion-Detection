import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import torch
import torch.nn.functional as F
from torchvision import transforms

from model.cnn_model import EmotionCNN

# Emotion labels (FER2013 order)
emotion_labels = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Sad",
    "Surprise",
    "Neutral"
]

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load trained model
model = EmotionCNN().to(device)
model.load_state_dict(torch.load("emotion_cnn.pth", map_location=device))
model.eval()

print("Model loaded")

# Face detector
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
print("Haar cascade loaded:", not face_cascade.empty())

# Image preprocessing (same as training)
transform = transforms.Compose([
    transforms.ToTensor(),              # NumPy → Tensor
    transforms.Normalize((0.5,), (0.5,))
])


# Webcam
cap = cv2.VideoCapture(0)
print("Webcam opened:", cap.isOpened())

print("Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (48, 48))
        face = transform(face).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(face)
            probs = F.softmax(output, dim=1)
            emotion = emotion_labels[torch.argmax(probs).item()]
            confidence = torch.max(probs).item()

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(
            frame,
            f"{emotion} ({confidence:.2f})",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )

    cv2.imshow("Emotion Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
