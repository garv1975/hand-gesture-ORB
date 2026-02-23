import cv2
import pickle
import random
from collections import deque, Counter

# ---------------------------
# SETTINGS
# ---------------------------
MAX_SAMPLES_PER_GESTURE = 25
PROCESS_EVERY_N_FRAMES = 5
ROI_SIZE = 250
SMOOTHING_FRAMES = 10

orb = cv2.ORB_create(nfeatures=200)
bf = cv2.BFMatcher(cv2.NORM_HAMMING)

with open("gesture_orb_database.pkl", "rb") as f:
    full_database = pickle.load(f)

# Reduce database size
gesture_groups = {}
for entry in full_database:
    label = entry["label"]
    if label not in gesture_groups:
        gesture_groups[label] = []
    gesture_groups[label].append(entry)

reduced_database = []
for label in gesture_groups:
    samples = gesture_groups[label]
    reduced_database.extend(random.sample(
        samples,
        min(MAX_SAMPLES_PER_GESTURE, len(samples))
    ))

print("Database optimized.")

# ---------------------------
# Webcam
# ---------------------------

cap = cv2.VideoCapture(0)
frame_count = 0
prediction_history = deque(maxlen=SMOOTHING_FRAMES)
stable_label = "Unknown"

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # Define ROI (center box)
    x1 = w//2 - ROI_SIZE//2
    y1 = h//2 - ROI_SIZE//2
    x2 = x1 + ROI_SIZE
    y2 = y1 + ROI_SIZE

    roi = frame[y1:y2, x1:x2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (150, 150))

    frame_count += 1

    if frame_count % PROCESS_EVERY_N_FRAMES == 0:

        kp, des = orb.detectAndCompute(gray, None)

        best_label = "Unknown"
        max_matches = 0

        if des is not None:
            for entry in reduced_database:
                train_des = entry["descriptor"]
                label = entry["label"]

                matches = bf.match(des, train_des)
                good_matches = [m for m in matches if m.distance < 50]

                if len(good_matches) > max_matches:
                    max_matches = len(good_matches)
                    best_label = label

        prediction_history.append(best_label)

        if len(prediction_history) > 0:
            stable_label = Counter(prediction_history).most_common(1)[0][0]

    # Draw ROI box
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)

    # Show stable prediction
    cv2.putText(frame, stable_label, (50,50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (0,255,0), 2)

    cv2.imshow("Improved ORB Gesture Recognition", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()