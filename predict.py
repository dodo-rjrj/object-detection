import cv2
import numpy as np
import tensorflow as tf
import os

from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# =========================
# CONFIG
# =========================

IMG_SIZE = 224

CLASSES = [
    "airplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "casque",
    "cat",
    "chair",
    "chairs_table",
    "cow",
    "dog",
    "man",
    "motorcycle",
    "plant",
    "sheep",
    "sofa",
    "souris",
    "train",
    "tv"
]

CONFIDENCE_THRESHOLD = 70

# =========================
# LOAD MODEL
# =========================

model = tf.keras.models.load_model("model.h5")

# =========================
# PREDICTION FUNCTION
# =========================

def predict_frame(frame):

    # Resize image
    img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))

    # Convert to array
    img = np.array(img, dtype=np.float32)

    # MobileNet preprocessing
    img = preprocess_input(img)

    # Add batch dimension
    img = np.expand_dims(img, axis=0)

    # Predict
    pred = model.predict(img, verbose=0)[0]

    # Best prediction
    idx = int(np.argmax(pred))
    conf = float(pred[idx]) * 100

    # Confidence threshold
    if conf < CONFIDENCE_THRESHOLD:
        return "Unknown", conf, pred

    label = CLASSES[idx]

    return label, conf, pred


# =========================
# DISPLAY TOP PREDICTIONS
# =========================

def show_top_predictions(pred, top=3):

    print("\nTop predictions:")

    top_indices = np.argsort(pred)[-top:][::-1]

    for i in top_indices:
        print(f"{CLASSES[i]} : {pred[i] * 100:.2f}%")


# =========================
# CAMERA MODE
# =========================

def run_camera():

    cap = cv2.VideoCapture(0)

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        # ROI CENTER
        h, w = frame.shape[:2]

        cx, cy = w // 2, h // 2
        size = 200

        x1 = max(0, cx - size)
        y1 = max(0, cy - size)

        x2 = min(w, cx + size)
        y2 = min(h, cy + size)

        roi = frame[y1:y2, x1:x2]

        # Prediction
        label, conf, pred = predict_frame(roi)

        # Rectangle
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Text
        text = f"{label} ({conf:.1f}%)"

        cv2.putText(
            frame,
            text,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        # Display
        cv2.imshow("Object Detection - Camera", frame)

        # Quit
        key = cv2.waitKey(1)

        if key & 0xFF == ord('q'):
            break

        # Show top predictions
        if key & 0xFF == ord('p'):
            show_top_predictions(pred)

    cap.release()
    cv2.destroyAllWindows()


# =========================
# IMAGE MODE
# =========================

def run_image(path):

    if not os.path.exists(path):
        print(f"File not found: {path}")
        return

    frame = cv2.imread(path)

    label, conf, pred = predict_frame(frame)

    # Show top predictions
    show_top_predictions(pred)

    # Put label
    cv2.putText(
        frame,
        f"{label} ({conf:.1f}%)",
        (10, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Object Detection - Image", frame)

    cv2.waitKey(0)

    cv2.destroyAllWindows()


# =========================
# MAIN MENU
# =========================

print("\n========== OBJECT DETECTION ==========")
print("1 - Camera")
print("2 - Upload image")

choice = input("\nEnter your choice (1 or 2): ").strip()

if choice == "1":

    run_camera()

elif choice == "2":

    path = input("\nEnter image path: ").strip()

    run_image(path)

else:

    print("Invalid choice.")

