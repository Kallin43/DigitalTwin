import cv2
import mediapipe as mp
import numpy as np
import time
import json

# Initialize MediaPipe
mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh()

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

# Webcam
cap = cv2.VideoCapture(0)

# Variables
threshold = 0.25
blink_frames = 0
blink_count = 0

ear_list = []

start_time = time.time()

print("Calibration started...")
print("Please stay relaxed and look naturally at the screen.")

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

                blink_frames = 0

            # Display
            cv2.putText(frame,
                        "Calibrating...",
                        (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2)

            elapsed = int(current_time - start_time)

            cv2.putText(frame,
                        f"Time: {elapsed}s / 60s",
                        (30, 100),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (255, 255, 0),
                        2)

    cv2.imshow("Baseline Calibration", frame)

    # Stop after 60 seconds
    if current_time - start_time >= 60:
        break

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()

# Compute baseline metrics
duration = current_time - start_time

baseline_blink_rate = blink_count / duration * 60
baseline_ear = sum(ear_list) / len(ear_list)
baseline_variance = np.var(ear_list)

baseline_data = {
    "baseline_blink_rate": baseline_blink_rate,
    "baseline_ear": baseline_ear,
    "baseline_variance": baseline_variance
}

# Save baseline
with open("baseline.json", "w") as f:
    json.dump(baseline_data, f, indent=4)

print("\nBaseline Calibration Complete!")
print(baseline_data)