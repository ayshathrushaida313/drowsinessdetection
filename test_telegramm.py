import cv2
import dlib
import os
import pygame
import pyttsx3
import threading
import numpy as np
import requests
from imutils import face_utils
from scipy.spatial import distance

# ---------------- SOUND ----------------
pygame.mixer.init()

# ---------------- TELEGRAM ----------------
BOT_TOKEN = "8629551072:AAHyOeVh-KKrP7EPRx6jBhRtKkQ6HwGp-h0"
CHAT_ID   = "7971133985"

def send_telegram(img_path):
    try:
        print("Telegram sending...")
        loc     = requests.get("http://ipinfo.io/json", timeout=5).json()
        city    = loc.get("city", "Unknown")
        region  = loc.get("region", "Unknown")
        coords  = loc.get("loc", "0,0")
        maps    = f"https://maps.google.com/?q={coords}"
        msg     = f"DROWSINESS ALERT! Driver is drowsy! Location: {city}, {region} Maps: {maps}"
        r1 = requests.post(f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage",
                      data={"chat_id": CHAT_ID, "text": msg})
        print(f"Message sent: {r1.status_code}")
        with open(img_path, "rb") as photo:
            r2 = requests.post(f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto",
                          data={"chat_id": CHAT_ID}, files={"photo": photo})
        print(f"Photo sent: {r2.status_code}")
    except Exception as e:
        print(f"Telegram error: {e}")

# ---------------- VOICE ----------------
def speak(text):
    def run():
        try:
            e = pyttsx3.init()
            e.say(text)
            e.runAndWait()
        except:
            pass
    threading.Thread(target=run, daemon=True).start()

# ---------------- EAR FUNCTION ----------------
def eye_aspect_ratio(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

# ---------------- SETTINGS ----------------
thresh        = 0.32
frame_check   = 10
fatigue_score = 0
telegram_sent = False
flag          = 0

# ---------------- MODEL ----------------
detect = dlib.get_frontal_face_detector()
predict = dlib.shape_predictor(
    os.path.join(os.path.dirname(__file__), "shape_predictor_68_face_landmarks.dat")
)

(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS["right_eye"]

# ---------------- CAMERA ----------------
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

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

        leftEAR  = eye_aspect_ratio(leftEye)
        rightEAR = eye_aspect_ratio(rightEye)
        ear      = (leftEAR + rightEAR) / 2.0

        # -------- FATIGUE SCORE --------
        if ear < thresh:
            flag          += 1
            fatigue_score  = min(100, fatigue_score + 3)
        else:
            flag          = 0
            fatigue_score = max(0, fatigue_score - 1)
            telegram_sent = False

        # -------- COLOR + STATUS --------
        if fatigue_score < 30:
            color  = (0, 255, 0)
            status = "ALERT"
        elif fatigue_score < 60:
            color  = (0, 165, 255)
            status = "DROWSY"
        else:
            color  = (0, 0, 255)
            status = "DANGER"

        # -------- SCREEN DISPLAY --------
        cv2.putText(frame, f"EAR: {ear:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(frame, f"FATIGUE: {fatigue_score}%", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(frame, f"STATUS: {status}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # -------- FATIGUE BAR --------
        cv2.rectangle(frame, (10, 110), (210, 130), (50, 50, 50), -1)
        bar_width = int(2 * fatigue_score)
        cv2.rectangle(frame, (10, 110), (10 + bar_width, 130), color, -1)
        cv2.rectangle(frame, (10, 110), (210, 130), (255, 255, 255), 1)

        # -------- ALERTS --------
        if flag >= frame_check:
            pygame.mixer.music.load("alarm.wav")
            pygame.mixer.music.play()
            speak("Warning! Drowsiness detected. Please take a break.")
            cv2.putText(frame, "DROWSINESS ALERT!", (130, 250),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            if not telegram_sent:
                print("Triggering Telegram!")
                cv2.imwrite("alert.jpg", frame)
                threading.Thread(target=send_telegram, args=("alert.jpg",), daemon=True).start()
                telegram_sent = True
        else:
            pygame.mixer.music.stop()

    cv2.imshow("Driver Drowsiness Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()