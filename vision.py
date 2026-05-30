import cv2
import mediapipe as mp
import numpy as np
import time
import pandas as pd
import os
import json

with open("baseline.json", "r") as f:
    baseline = json.load(f)

baseline_blink_rate = baseline["baseline_blink_rate"]
baseline_ear = baseline["baseline_ear"]
baseline_variance = baseline["baseline_variance"]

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

    ear = (vertical1 + vertical2) / (2.0 * horizontal)
    return ear

# Camera
cap = cv2.VideoCapture(0)

# Blink variables
blink_count = 0
threshold = 0.25
blink_frames = 0

# Time + feature tracking
start_time = time.time()
ear_list = []
blink_timestamps = []

# Create data file if not exists
if not os.path.exists("data.csv"):
    pd.DataFrame(columns=["blink_rate", "avg_ear", "ear_variance", "label"]).to_csv("data.csv", index=False)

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

            left_ear = get_ear(LEFT_EYE, landmarks, w, h)
            right_ear = get_ear(RIGHT_EYE, landmarks, w, h)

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

            # Display EAR + Blink count
            cv2.putText(frame, f"EAR: {ear:.2f}", (30, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            cv2.putText(frame, f"Blinks: {blink_count}", (30, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    # Every 60 seconds → compute features
    if current_time - start_time >= 15 and len(ear_list) > 0:
        duration = current_time - start_time

        blink_rate = len(blink_timestamps) / duration * 60
        avg_ear = sum(ear_list) / len(ear_list)
        ear_variance = np.var(ear_list)

        normalized_blink = blink_rate / baseline_blink_rate
        normalized_ear = avg_ear / baseline_ear
        normalized_variance = ear_variance / baseline_variance

        # Simple fatigue logic
        if blink_rate > 20:
            state = "Fatigued"
        elif blink_rate > 10:
            state = "Neutral"
        else:
            state = "Focused"

        print("\n--- Data Window ---")
        print("Blink Rate:", blink_rate)
        print("Avg EAR:", avg_ear)
        print("EAR Variance:", ear_variance)
        print("State:", state)

        # Save to CSV
        data = {
            "normalized_blink": normalized_blink,
            "normalized_ear": normalized_ear,
            "normalized_variance": normalized_variance,
            "label": state
        }

        df = pd.DataFrame([data])
        df.to_csv("data.csv", mode='a', header=False, index=False)

        # Reset
        start_time = current_time
        ear_list = []
        blink_timestamps = []

    # Display state
    cv2.putText(frame, f"State: {state if 'state' in locals() else 'Detecting...'}",
                (30, 110), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    cv2.imshow("Cognitive State Monitor", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()