import cv2
import time
import requests

# ================= TELEGRAM SETTINGS =================
BOT_TOKEN = "YOUR_BOT_TOKEN"
CHAT_ID = "YOUR_CHAT_ID"

# ================= SEND ALERT MESSAGE =================
def send_alert():

    try:
        requests.post(
            f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage",
            data={
                "chat_id": CHAT_ID,
                "text": "⚠️ Driver is drowsy!"
            }
        )

        print("Alert message sent")

    except Exception as e:
        print("Alert failed:", e)

# ================= SEND PHOTO =================
def send_photo(frame):

    try:
        file_path = "driver.jpg"

        cv2.imwrite(file_path, frame)

        with open(file_path, "rb") as photo:

            requests.post(
                f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto",
                data={"chat_id": CHAT_ID},
                files={"photo": photo}
            )

        print("Photo sent")

    except Exception as e:
        print("Photo failed:", e)

# ================= SEND LOCATION =================
def send_location():

    try:
        res = requests.get("https://ipinfo.io").json()

        lat, lon = res["loc"].split(",")

        requests.post(
            f"https://api.telegram.org/bot{BOT_TOKEN}/sendLocation",
            data={
                "chat_id": CHAT_ID,
                "latitude": lat,
                "longitude": lon
            }
        )

        print("Location sent")

    except Exception as e:
        print("Location failed:", e)

# ================= LOAD EYE DETECTOR =================
eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)

# ================= CAMERA =================
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera not working")
    exit()

# ================= VARIABLES =================
last_sent = 0

eye_closed_start = None

send_test = True

# ================= MAIN LOOP =================
while True:

    ret, frame = cap.read()

    if not ret:
        print("Frame not received")
        break

    # ================= TEST TELEGRAM =================
    if send_test:

        print("FORCE SENDING TEST...")

        send_alert()

        send_photo(frame)

        send_location()

        time.sleep(2)

        send_test = False

    # ================= PROCESS FRAME =================
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    eyes = eye_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5
    )

    # ================= NO EYES DETECTED =================
    if len(eyes) == 0:

        if eye_closed_start is None:
            eye_closed_start = time.time()

        duration = time.time() - eye_closed_start

        cv2.putText(
            frame,
            f"Eyes Closed: {int(duration)} sec",
            (50, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

        # ================= DROWSINESS =================
        if duration > 3:

            cv2.putText(
                frame,
                "DROWSY!",
                (50, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.5,
                (0, 0, 255),
                3
            )

            current_time = time.time()

            # Send every 10 seconds only
            if current_time - last_sent > 10:

                print("Sending drowsiness alert...")

                send_alert()

                send_photo(frame)

                send_location()

                last_sent = current_time

    # ================= EYES DETECTED =================
    else:

        eye_closed_start = None

        cv2.putText(
            frame,
            "AWAKE",
            (50, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.5,
            (0, 255, 0),
            3
        )

        # Draw rectangles around eyes
        for (x, y, w, h) in eyes:

            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

    # ================= SHOW WINDOW =================
    cv2.imshow("Driver Drowsiness Detection", frame)

    # Press ESC to exit
    if cv2.waitKey(1) & 0xFF == 27:
        break

# ================= CLEANUP =================
cap.release()

cv2.destroyAllWindows()