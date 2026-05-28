from ultralytics import YOLO
import cv2

# =========================
# LOAD YOLO MODEL
# =========================

model = YOLO("yolo/yolov8n.pt")

# =========================
# OPEN WEBCAM
# =========================

cap = cv2.VideoCapture(0)

# =========================
# MAIN LOOP
# =========================

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # YOLO prediction
    results = model(frame)

    # Draw detections
    annotated_frame = results[0].plot()

    # Show frame
    cv2.imshow("YOLOv8 Object Detection", annotated_frame)

    # Quit with Q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# =========================
# CLEANUP
# =========================

cap.release()
cv2.destroyAllWindows()

