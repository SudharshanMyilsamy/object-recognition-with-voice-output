import cv2
from ultralytics import YOLO
import pyttsx3
import time

# Initialize text to speech
engine = pyttsx3.init()
engine.setProperty('rate', 160)

# Load YOLO model
model = YOLO("yolov8n.pt")

# Open webcam
cap = cv2.VideoCapture(0)

last_spoken = ""
last_time = 0
speech_delay = 3  # seconds

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to access camera")
        break

    results = model(frame, stream=True)

    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            current_time = time.time()
            if label != last_spoken and current_time - last_time > speech_delay:
                engine.say(f"{label} detected")
                engine.runAndWait()
                last_spoken = label
                last_time = current_time

    cv2.imshow("AI Object Detection with Voice", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC key
        break

cap.release()
cv2.destroyAllWindows()
