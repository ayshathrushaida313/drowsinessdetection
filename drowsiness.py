import numpy as np
import pyttsx3
import threading
import cv2
import dlib
import os
import pygame
from imutils import face_utils
from scipy.spatial import distance

# ================= SOUND =================
pygame.mixer.init()

engine = pyttsx3.init()
engine.setProperty('rate', 150)

def speak(text):
    threading.Thread(
        target=lambda: (engine.say(text), engine.runAndWait()),
        daemon=True
    ).start()

# ================= EAR FUNCTION =================
def eye_aspect_ratio(eye):

    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])

    ear = (A + B) / (2.0 * C)

    return ear

# ================= SETTINGS =================
frame_check = 20
flag = 0

thresh = 0.18

calibration_frames = 50
ear_list = []
calibrated = False

alarm_playing = False

# ================= LOAD DLIB =================
detect = dlib.get_frontal_face_detector()

predictor_path = os.path.join(
    os.path.dirname(__file__),
    "shape_predictor_68_face_landmarks.dat"
)

predict = dlib.shape_predictor(predictor_path)

# Eye indexes
(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS["right_eye"]

# ================= CAMERA =================
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Cannot access camera")
    exit()

# ================= MAIN LOOP =================
while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.resize(frame, (640, 480))

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    subjects = detect(gray, 0)

    for subject in subjects:

        # ================= LANDMARKS =================
        shape = predict(gray, subject)

        shape = face_utils.shape_to_np(shape)

        # ================= HEAD POSE =================
        image_points = np.array([
            shape[30],  # Nose tip
            shape[8],   # Chin
            shape[36],  # Left eye left corner
            shape[45],  # Right eye right corner
            shape[48],  # Left mouth corner
            shape[54]   # Right mouth corner
        ], dtype="double")

        model_points = np.array([
            (0.0, 0.0, 0.0),             # Nose tip
            (0.0, -330.0, -65.0),        # Chin
            (-225.0, 170.0, -135.0),     # Left eye
            (225.0, 170.0, -135.0),      # Right eye
            (-150.0, -150.0, -125.0),    # Left mouth
            (150.0, -150.0, -125.0)      # Right mouth
        ])

        (h, w) = frame.shape[:2]

        focal_length = w

        center = (w / 2, h / 2)

        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype="double")

        dist_coeffs = np.zeros((4, 1))

        success, rotation_vector, translation_vector = cv2.solvePnP(
            model_points,
            image_points,
            camera_matrix,
            dist_coeffs
        )

        rmat, _ = cv2.Rodrigues(rotation_vector)

        angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)

        pitch = angles[0]

        # ================= HEAD STATUS =================
        if pitch > 15:

            head_drowsy = True

            cv2.putText(
                frame,
                "HEAD DOWN",
                (50, 150),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
            )

        else:

            head_drowsy = False

            cv2.putText(
                frame,
                "HEAD NORMAL",
                (50, 150),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

        # ================= EYE DETECTION =================
        leftEye = shape[lStart:lEnd]
        rightEye = shape[rStart:rEnd]

        leftEAR = eye_aspect_ratio(leftEye)
        rightEAR = eye_aspect_ratio(rightEye)

        ear = (leftEAR + rightEAR) / 2.0

        # Draw eye contours
        leftEyeHull = cv2.convexHull(leftEye)
        rightEyeHull = cv2.convexHull(rightEye)

        cv2.drawContours(frame, [leftEyeHull], -1, (0, 255, 0), 1)
        cv2.drawContours(frame, [rightEyeHull], -1, (0, 255, 0), 1)

        # ================= CALIBRATION =================
        if not calibrated:

            ear_list.append(ear)

            cv2.putText(
                frame,
                "CALIBRATING...",
                (180, 220),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 0),
                2
            )

            if len(ear_list) >= calibration_frames:

                thresh = (sum(ear_list) / len(ear_list)) * 0.75

                calibrated = True

                print("New EAR Threshold:", thresh)

        # ================= SHOW EAR =================
        cv2.putText(
            frame,
            f"EAR: {ear:.2f}",
            (300, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        # ================= DROWSINESS DETECTION =================
        if calibrated and (ear < thresh or head_drowsy):

            flag += 1

            cv2.putText(
                frame,
                f"Drowsy Frames: {flag}",
                (300, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

            if flag >= frame_check:

                cv2.putText(
                    frame,
                    "DROWSINESS ALERT!",
                    (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    3
                )

                cv2.putText(
                    frame,
                    "STATUS: DROWSY",
                    (300, 150),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )

                # Alarm
                if not alarm_playing:

                    try:
                        pygame.mixer.music.load("alarm.wav")
                        pygame.mixer.music.play(-1)

                        speak("Warning! Drowsiness detected")

                        alarm_playing = True

                    except:
                        print("alarm.wav not found")

        else:

            flag = 0

            if alarm_playing:

                pygame.mixer.music.stop()

                alarm_playing = False

    # ================= WINDOW =================
    cv2.imshow("Driver Drowsiness Detection", frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ================= CLEANUP =================
cap.release()

cv2.destroyAllWindows()

pygame.mixer.quit()