import cv2
import numpy as np
import tensorflow as tf
import sys
import os

IMG_SIZE = 64
CLASSES = ["airplane", "bicycle", "bird", "boat", "bottle",
           "bus", "car","casque" "cat", "chair", "chairs_table",
           "cow", "dog", "man", "motorcycle", "plant",
           "sheep", "sofa", "souris", "train", "tv"]

model = tf.keras.models.load_model("model.h5")

def predict_frame(roi):
    img = cv2.resize(roi, (IMG_SIZE, IMG_SIZE)) / 255.0
    img = np.expand_dims(img, axis=0)
    pred = model.predict(img, verbose=0)[0]
    idx = int(np.argmax(pred))
    label = CLASSES[idx] if idx < len(CLASSES) else "unknown"
    conf = pred[idx] * 100
    return label, conf

def run_camera():
    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        h, w = frame.shape[:2]
        cx, cy = w//2, h//2
        size = 200
        x1, y1 = max(0, cx-size), max(0, cy-size)
        x2, y2 = min(w, cx+size), min(h, cy+size)
        roi = frame[y1:y2, x1:x2]
        label, conf = predict_frame(roi)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"{label} ({conf:.1f}%)", (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Object Detection - Camera (Q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

def run_image(path):
    if not os.path.exists(path):
        print(f"File not found: {path}")
        return
    frame = cv2.imread(path)
    label, conf = predict_frame(frame)
    cv2.putText(frame, f"{label} ({conf:.1f}%)", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Object Detection - Image (any key to quit)", frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# --- MAIN ---
print("Choose mode:")
print("  1 - Camera")
print("  2 - Upload image")
choice = input("Enter 1 or 2: ").strip()

if choice == "1":
    run_camera()
elif choice == "2":
    path = input("Enter image path (ex: C:/Users/you/cat.jpg): ").strip()
    run_image(path)
else:
    print("Invalid choice")