import cv2
import numpy as np
import mediapipe as mp
import pyautogui
import tensorflow as tf
from collections import deque, Counter
import sys
from mediapipe.python.solutions import face_mesh as mp_face_mesh

print("=== FILE YANG JALAN: run.py ===")
print("PYTHON:", sys.executable)
print("MediaPipe:", mp.__file__)
print("Has solutions:", hasattr(mp, "solutions"))

# =========================
# Load model
# =========================
model = tf.keras.models.load_model("model_eye_tracking_mobilenetv3 (1).keras")
print("MODEL BERHASIL DI-LOAD")

# GANTI sesuai urutan class_names saat training
class_names = ['center', 'down', 'left', 'right', 'up']

# =========================
# MediaPipe Face Mesh
# =========================

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Landmark mata kiri MediaPipe
LEFT_EYE_IDX = [33, 133, 160, 159, 158, 144, 145, 153]

# Buffer stabilisasi
pred_buffer = deque(maxlen=8)
last_action = None

# Agar pyautogui tidak terlalu agresif
SCROLL_AMOUNT = 250

def preprocess_eye(eye_img):
    eye_img = cv2.resize(eye_img, (224, 224))
    eye_img = cv2.cvtColor(eye_img, cv2.COLOR_BGR2RGB)
    eye_img = eye_img.astype(np.float32)
    eye_img = tf.keras.applications.mobilenet_v3.preprocess_input(eye_img)
    eye_img = np.expand_dims(eye_img, axis=0)
    return eye_img

def get_stable_prediction(buffer):
    if len(buffer) < buffer.maxlen:
        return None
    most_common, count = Counter(buffer).most_common(1)[0]
    if count >= 6:
        return most_common
    return None

cap = cv2.VideoCapture(0)
print("Camera opened:", cap.isOpened())

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    predicted_label = "No Face"

    if results.multi_face_landmarks:
        face_landmarks = results.multi_face_landmarks[0]

        # Ambil titik-titik mata kiri
        points = []
        for idx in LEFT_EYE_IDX:
            lm = face_landmarks.landmark[idx]
            x, y = int(lm.x * w), int(lm.y * h)
            points.append((x, y))
            cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

        # Bounding box mata
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]

        x_min, x_max = max(min(xs) - 10, 0), min(max(xs) + 10, w)
        y_min, y_max = max(min(ys) - 10, 0), min(max(ys) + 10, h)

        eye_crop = frame[y_min:y_max, x_min:x_max]

        if eye_crop.size != 0:
            input_img = preprocess_eye(eye_crop)
            preds = model.predict(input_img, verbose=0)[0]
            pred_idx = np.argmax(preds)
            confidence = float(preds[pred_idx])
            predicted_label = class_names[pred_idx]

            # hanya pakai prediksi yang cukup yakin
            if confidence > 0.70:
                pred_buffer.append(predicted_label)

            stable_pred = get_stable_prediction(pred_buffer)

            # gambar kotak crop
            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (255, 0, 0), 2)

            # aksi browser / window aktif
            if stable_pred is not None and stable_pred != last_action:
                if stable_pred == "up":
                    pyautogui.scroll(SCROLL_AMOUNT)
                    last_action = stable_pred
                elif stable_pred == "down":
                    pyautogui.scroll(-SCROLL_AMOUNT)
                    last_action = stable_pred
                elif stable_pred == "center":
                    last_action = "center"
                elif stable_pred in ["left", "right"]:
                    # sementara belum dipakai
                    last_action = stable_pred

            # tampilkan prediksi
            cv2.putText(
                frame,
                f"Pred: {predicted_label} ({confidence:.2f})",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            if stable_pred is not None:
                cv2.putText(
                    frame,
                    f"Stable: {stable_pred}",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2
                )

    cv2.imshow("Eye Tracking Browser Scroll", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()