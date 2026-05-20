import cv2
import dlib
import os
import pygame
import pyttsx3
import threading
import numpy as np
from imutils import face_utils
from scipy.spatial import distance

# ---------------- SOUND ----------------
pygame.mixer.init()

# ---------------- VOICE ----------------
engine = pyttsx3.init()
engine.setProperty('rate', 150)

def speak(text):
    threading.Thread(target=lambda: (engine.say(text), engine.runAndWait()), daemon=True).start()

# ---------------- EAR FUNCTION ----------------
def eye_aspect_ratio(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

# ---------------- YAWN FUNCTION ----------------
def mouth_aspect_ratio(mouth):
    A = distance.euclidean(mouth[13], mouth[19])
    B = distance.euclidean(mouth[14], mouth[18])
    C = distance.euclidean(mouth[15], mouth[17])
    D = distance.euclidean(mouth[12], mouth[16])
    return (A + B + C) / (3.0 * D)

# ---------------- HEAD POSE FUNCTION ----------------
def get_head_pose(shape, frame):
    image_points = np.array([
        shape[30],  # Nose tip
        shape[8],   # Chin
        shape[36],  # Left eye corner
        shape[45],  # Right eye corner
        shape[48],  # Left mouth corner
        shape[54],  # Right mouth corner
    ], dtype="double")

    h, w = frame.shape[:2]
    focal_length = w
    center = (w / 2, h / 2)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype="double")

    model_points = np.array([
        (0.0, 0.0, 0.0),
        (0.0, -330.0, -65.0),
        (-225.0, 170.0, -135.0),
        (225.0, 170.0, -135.0),
        (-150.0, -150.0, -125.0),
        (150.0, -150.0, -125.0)
    ])

    dist_coeffs = np.zeros((4, 1))
    success, rotation_vector, translation_vector = cv2.solvePnP(
        model_points, image_points, camera_matrix, dist_coeffs)

    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rotation_matrix)
    pitch = angles[0]
    return pitch

# ---------------- SETTINGS ----------------
thresh      = 0.28   # EAR threshold
frame_check = 10     # frames before drowsy alert  
head_thresh = 8    # pitch angle for head nod

# ---------------- MODEL ----------------
detect = dlib.get_frontal_face_detector()
predict = dlib.shape_predictor(
    os.path.join(os.path.dirname(__file__), "shape_predictor_68_face_landmarks.dat")
)

(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS["right_eye"]
(mStart, mEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS["mouth"]

# ---------------- CAMERA ----------------
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
flag       = 0
head_flag  = 0

# ---------------- LOOP ----------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (640, 480))
    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    subjects = detect(gray, 0)

    for subject in subjects:
        shape    = predict(gray, subject)
        shape_np = face_utils.shape_to_np(shape)

        leftEye  = shape_np[lStart:lEnd]
        rightEye = shape_np[rStart:rEnd]
        mouth    = shape_np[mStart:mEnd]

        leftEAR  = eye_aspect_ratio(leftEye)
        rightEAR = eye_aspect_ratio(rightEye)
        ear      = (leftEAR + rightEAR) / 2.0
        mar      = mouth_aspect_ratio(mouth)
        pitch    = get_head_pose(shape_np, frame)

        # -------- SHOW VALUES ON SCREEN --------
        cv2.putText(frame, f"EAR: {ear:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(frame, f"HEAD: {pitch:.1f}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # -------- EYE DROWSINESS --------
        if ear < thresh:
            flag += 1
            if flag >= frame_check:
                pygame.mixer.music.load("alarm.wav")
                pygame.mixer.music.play()
                speak("Warning! Drowsiness detected. Please take a break.")
                cv2.putText(frame, "DROWSINESS ALERT!", (150, 250),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        else:
            flag = 0
            pygame.mixer.music.stop()

        # -------- YAWN DETECTION --------
       

        # -------- HEAD POSE --------
        if pitch > head_thresh:
            head_flag += 1
            if head_flag >= frame_check:
                speak("Head dropping. Please stay alert.")
                cv2.putText(frame, "HEAD NOD DETECTED!", (150, 350),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        else:
            head_flag = 0

    cv2.imshow("Driver Drowsiness Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ---------------- CLEANUP ----------------
cap.release()
cv2.destroyAllWindows()