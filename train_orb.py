import cv2
import os
import pickle
from tqdm import tqdm

dataset_path = "leapGestRecog"
orb = cv2.ORB_create(nfeatures=300)

gesture_database = []

print("Extracting ORB Features...\n")

for person in os.listdir(dataset_path):
    person_path = os.path.join(dataset_path, person)

    if not os.path.isdir(person_path):
        continue

    for gesture in os.listdir(person_path):
        gesture_path = os.path.join(person_path, gesture)

        if not os.path.isdir(gesture_path):
            continue

        parts = gesture.split("_")

        if len(parts) >= 2:
            gesture_name = parts[1]
        else:
            continue

        for img_name in tqdm(os.listdir(gesture_path), desc=gesture_name, leave=False):
            img_path = os.path.join(gesture_path, img_name)
            img = cv2.imread(img_path, 0)

            if img is None:
                continue

            img = cv2.resize(img, (150, 150))

            kp, des = orb.detectAndCompute(img, None)

            if des is not None:
                gesture_database.append({
                    "label": gesture_name,
                    "descriptor": des
                })

with open("gesture_orb_database.pkl", "wb") as f:
    pickle.dump(gesture_database, f)

print("\nTraining Completed Successfully!")