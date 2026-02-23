import cv2
import pickle

orb = cv2.ORB_create(nfeatures=300)
bf = cv2.BFMatcher(cv2.NORM_HAMMING)

with open("gesture_orb_database.pkl", "rb") as f:
    gesture_database = pickle.load(f)

def predict(image_path):
    img = cv2.imread(image_path, 0)

    if img is None:
        return "Image not found!"

    img = cv2.resize(img, (150, 150))
    kp, des = orb.detectAndCompute(img, None)

    if des is None:
        return "No features detected"

    best_label = "Unknown"
    max_matches = 0

    for entry in gesture_database:
        train_des = entry["descriptor"]
        label = entry["label"]

        matches = bf.match(des, train_des)

        good_matches = [m for m in matches if m.distance < 50]

        if len(good_matches) > max_matches:
            max_matches = len(good_matches)
            best_label = label

    return best_label

print("Prediction:", predict("sample.jpg"))