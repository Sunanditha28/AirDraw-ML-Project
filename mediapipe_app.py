import cv2
import mediapipe as mp
import numpy as np
import joblib
from skimage.feature import hog
import time

# -------------------------------
# Load Model
# -------------------------------
model = joblib.load("airdraw_knn_model.pkl")
label_encoder = joblib.load("label_encoder.pkl")

# -------------------------------
# MediaPipe Setup
# -------------------------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# -------------------------------
# Webcam
# -------------------------------
cap = cv2.VideoCapture(0)

cap.set(3, 640)
cap.set(4, 900)

# -------------------------------
# Variables
# -------------------------------
canvas = np.zeros((700, 640, 3), dtype=np.uint8)

prediction = ""
confidence = 0

prev_x = None
prev_y = None

drawing = False
last_draw_time = time.time()

IMG_SIZE = 64

# FPS
p_time = 0

def fingers_up(hand_landmarks):

    tips = [4, 8, 12, 16, 20]

    fingers = []

    # Thumb
    if hand_landmarks.landmark[tips[0]].x < hand_landmarks.landmark[tips[0]-1].x:
        fingers.append(1)
    else:
        fingers.append(0)

    # Other Fingers
    for tip in tips[1:]:

        if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[tip-2].y:
            fingers.append(1)
        else:
            fingers.append(0)

    return fingers


def predict_letter(canvas):

    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)

    # Binary threshold
    _, thresh = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY)

    # Find contours
    contours, _ = cv2.findContours(
        thresh,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if len(contours) == 0:
        return "", 0

    # Largest contour
    contour = max(contours, key=cv2.contourArea)

    if cv2.contourArea(contour) < 400:
        return "", 0

    x, y, w, h = cv2.boundingRect(contour)

    padding = 20

    x = max(0, x-padding)
    y = max(0, y-padding)

    w = min(canvas.shape[1]-x, w+padding*2)
    h = min(canvas.shape[0]-y, h+padding*2)

    roi = thresh[y:y+h, x:x+w]

    # Make square
    size = max(roi.shape)

    square = np.zeros((size, size), dtype=np.uint8)

    y_offset = (size-roi.shape[0])//2
    x_offset = (size-roi.shape[1])//2

    square[
        y_offset:y_offset+roi.shape[0],
        x_offset:x_offset+roi.shape[1]
    ] = roi

    resized = cv2.resize(square, (64,64))

    resized = resized.astype("float32")/255.0

    features = hog(
        resized,
        orientations=9,
        pixels_per_cell=(8,8),
        cells_per_block=(2,2),
        block_norm="L2-Hys"
    )

    pred = model.predict(features.reshape(1,-1))[0]

    # Confidence
    if hasattr(model, "predict_proba"):
        conf = np.max(model.predict_proba(features.reshape(1,-1)))
    else:
        conf = 0

    letter = label_encoder.inverse_transform([pred])[0]

    return letter, conf

while True:

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)
    if results.multi_hand_landmarks:

        hand = results.multi_hand_landmarks[0]

        mp_draw.draw_landmarks(
            frame,
            hand,
            mp_hands.HAND_CONNECTIONS
        )

        fingers = fingers_up(hand)

        h, w, _ = frame.shape

        x = int(hand.landmark[8].x * w)
        y = int(hand.landmark[8].y * h)
        # Draw only:
        # Index finger UP
        # Middle finger DOWN

        # -------------------------------
        # Draw Mode
        # -------------------------------
        if fingers[1] == 1 and fingers[2] == 0:

            drawing = True

            cv2.circle(frame, (x, y), 12, (0,255,0), -1)

            if prev_x is None:
                prev_x = x
                prev_y = y

            # Draw smooth white line
            cv2.line(
                canvas,
                (prev_x, prev_y),
                (x, y),
                (255,255,255),
                18
            )

            prev_x = x
            prev_y = y

            last_draw_time = time.time()

        # -------------------------------
        # Stop Drawing
        # -------------------------------
        else:

            drawing = False

            prev_x = None
            prev_y = None

    cv2.putText(
        frame,
        "Draw: Index Finger | C: Clear | Q: Quit",
        (20,35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255,255,0),
        2
    )

    cv2.putText(
        frame,
        f"Prediction : {prediction}",
        (20,70),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )

    cv2.putText(
        frame,
        f"Confidence : {confidence*100:.1f}%",
        (20,105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0,255,255),
        2
    )

    # FPS
    c_time = time.time()

    fps = 1 / (c_time - p_time + 0.0001)

    p_time = c_time

    cv2.putText(
        frame,
        f"FPS : {int(fps)}",
        (1100,35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255,255,255),
        2
    )
    cv2.imshow("Canvas", canvas)
    # Predict automatically after user stops drawing
    if not drawing:

        if time.time() - last_draw_time > 1:

            prediction, confidence = predict_letter(canvas)
    cv2.imshow("AirDraw AI", frame)

    key = cv2.waitKey(1) & 0xFF

    # Clear Canvas
    if key == ord("c"):

        canvas[:] = 0

        prediction = ""
        confidence = 0

        prev_x = None
        prev_y = None

    # Quit
    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()