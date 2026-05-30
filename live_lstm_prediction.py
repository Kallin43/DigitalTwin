import cv2
import mediapipe as mp
import numpy as np
import time
from collections import deque
from tensorflow.keras.models import load_model

# Load trained LSTM model
model = load_model("lstm_fatigue_model.keras")

# Label mapping (CHANGE if your encoder output differs)
labels = {
    0: "Fatigued",
    1: "Focused",
    2: "Neutral"
}

WINDOW = 10
sequence_buffer = deque(maxlen=WINDOW)

# Initialize MediaPipe
mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh()

# Eye landmark indices
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# EAR function
def get_ear(eye_points, landmarks, w, h):
    coords = []

    for point in eye_points:
        lm = landmarks[point]
        coords.append((int(lm.x * w), int(lm.y * h)))

    p1, p2, p3, p4, p5, p6 = coords

    vertical1 = np.linalg.norm(np.array(p2) - np.array(p6))
    vertical2 = np.linalg.norm(np.array(p3) - np.array(p5))
    horizontal = np.linalg.norm(np.array(p1) - np.array(p4))

    return (vertical1 + vertical2) / (2.0 * horizontal)

# Camera
cap = cv2.VideoCapture(0)

# Blink variables
blink_count = 0
threshold = 0.22
blink_frames = 0

# Feature tracking
start_time = time.time()
ear_list = []
blink_timestamps = []

state = "Collecting..."
confidence = 0.0

while True:

    ret, frame = cap.read()

    if not ret:
        break

    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = face_mesh.process(rgb)

    current_time = time.time()

    if results.multi_face_landmarks:

        for face_landmarks in results.multi_face_landmarks:

            landmarks = face_landmarks.landmark

            left_ear = get_ear(
                LEFT_EYE,
                landmarks,
                w,
                h
            )

            right_ear = get_ear(
                RIGHT_EYE,
                landmarks,
                w,
                h
            )

            ear = (left_ear + right_ear) / 2.0

            ear_list.append(ear)

            # Blink detection
            if ear < threshold:
                blink_frames += 1

            else:

                if blink_frames > 2:
                    blink_count += 1
                    blink_timestamps.append(current_time)

                blink_frames = 0

            cv2.putText(
                frame,
                f"EAR: {ear:.2f}",
                (30, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Blinks: {blink_count}",
                (30, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 255),
                2
            )

    # Every 15 seconds create one feature window
    if current_time - start_time >= 15 and len(ear_list) > 0:

        duration = current_time - start_time

        blink_rate = (
            len(blink_timestamps) / duration
        ) * 60

        avg_ear = np.mean(ear_list)

        ear_variance = np.var(ear_list)

        current_features = [
            blink_rate,
            avg_ear,
            ear_variance
        ]
        print("Features:", current_features)
        sequence_buffer.append(current_features)

        # Predict once we have 10 windows
        if len(sequence_buffer) == WINDOW:

            sequence = np.array(sequence_buffer)

            sequence = np.expand_dims(
                sequence,
                axis=0
            )

            prediction = model.predict(
                sequence,
                verbose=0
            )

            print("Raw Prediction:", prediction)

            predicted_class = np.argmax(
                prediction
            )

            confidence = np.max(prediction) * 100

            print("Predicted Class:", predicted_class)
            print("Confidence:", confidence)

            state = labels[predicted_class]

            if confidence < 50:
                state = "Uncertain"

            print("\n---------------------")
            print("Prediction:", state)
            print("Confidence:", round(confidence, 2))
            print("---------------------")

        # Reset window
        start_time = current_time
        ear_list = []
        blink_timestamps = []

    cv2.putText(
        frame,
        f"{state} ({confidence:.1f}%)",
        (30, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 0, 0),
        2
    )

    cv2.putText(
        frame,
        f"Buffer: {len(sequence_buffer)}/{WINDOW}",
        (30, 150),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )

    cv2.imshow(
        "LSTM Fatigue Detection",
        frame
    )

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()