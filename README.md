🖐️ Hand Gesture Recognition using ORB (OpenCV)

A real-time hand gesture recognition system built using the ORB (Oriented FAST and Rotated BRIEF) feature detection algorithm in OpenCV.

This project uses feature matching instead of deep learning to recognize gestures from the LeapGestRecog dataset.

📌 Dataset Used

Dataset: LeapGestRecog

Source: Kaggle
Link: https://www.kaggle.com/datasets/gti-upm/leapgestrecog

Dataset contains:

10 different hand gestures

10 different persons

~20,000 images

Gestures include:

Palm

Fist

L

OK

Thumb

C

Down

Index

Palm Moved

Fist Moved

🧠 Project Approach

This project uses feature-based recognition instead of deep learning.

Algorithm Used:

ORB (Oriented FAST and Rotated BRIEF)

Steps:

Load gesture images

Convert to grayscale

Resize images

Extract ORB keypoints & descriptors

Store descriptors in database

Use Brute Force Matcher (Hamming distance)

Compare real-time webcam frame with database

Predict gesture based on highest good matches

Apply smoothing for stable output

📂 Project Structure
hand_gesture_orb/
│
├── leapGestRecog/
├── train_orb.py
├── test_image.py
├── webcam_orb.py
├── gesture_orb_database.pkl
└── README.md
⚙️ Installation
1️⃣ Install Python

Download from:
https://www.python.org/downloads/

Make sure to check:
✔ Add Python to PATH

2️⃣ Install Required Libraries

Open terminal inside project folder:

pip install opencv-python numpy tqdm
🚀 How to Run
Step 1: Train the Model
python train_orb.py

This will:

Extract ORB features

Create file: gesture_orb_database.pkl

Training time:

3–8 minutes (depending on system)

Step 2: Test on Single Image
python test_image.py
Step 3: Run Real-Time Webcam Recognition
python webcam_orb.py

Press ESC to exit.

🔥 Performance Optimizations Implemented

To improve real-time performance:

Reduced ORB features

Limited database samples

Frame skipping

Region of Interest (ROI)

Prediction smoothing (majority voting)

📊 Expected Accuracy

Feature-based approach:

Accuracy: ~60–75%

Accuracy depends on:

Lighting conditions

Background simplicity

Hand orientation similarity

Distance from camera

⚠️ Limitations

ORB works better on textured objects

Hands have smooth surfaces

Background noise can affect detection

Not as accurate as CNN-based systems

📈 Future Improvements

Add skin segmentation

Use MediaPipe for hand detection

Replace ORB with CNN model

Use TensorFlow / PyTorch for deep learning

Improve gesture classification using voting system

🎓 Educational Purpose

This project demonstrates:

Feature detection using ORB

Keypoint extraction

Descriptor matching

Real-time image processing

Computer vision fundamentals

Difference between feature-based vs deep learning methods

👨‍💻 Technologies Used

Python

OpenCV

NumPy

ORB Algorithm

Brute Force Matcher

🏁 Conclusion

This project successfully implements a real-time hand gesture recognition system using classical computer vision techniques.

While ORB provides moderate accuracy, it effectively demonstrates feature matching concepts and serves as a strong foundation for understanding gesture recognition systems.

👨‍🎓 Author

Garv Gupta
Computer Vision Project