import requests
import threading
import pyttsx3
import pygame
from config import BOT_TOKEN, CHAT_ID, ALARM_PATH

# ---------------- SOUND ----------------
pygame.mixer.init()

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

# ---------------- ALARM ----------------
def play_alarm():
    pygame.mixer.music.load(ALARM_PATH)
    pygame.mixer.music.play()

def stop_alarm():
    pygame.mixer.music.stop()

# ---------------- TELEGRAM ----------------
def send_telegram(img_path):
    def run():
        try:
            loc    = requests.get("http://ipinfo.io/json", timeout=5).json()
            city   = loc.get("city", "Unknown")
            region = loc.get("region", "Unknown")
            coords = loc.get("loc", "0,0")
            maps   = f"https://maps.google.com/?q={coords}"
            msg    = f"🚨 DROWSINESS ALERT!\n\nDriver is drowsy!\n📍 Location: {city}, {region}\n🗺️ Maps: {maps}"
            requests.post(f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage",
                          data={"chat_id": CHAT_ID, "text": msg})
            with open(img_path, "rb") as photo:
                requests.post(f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto",
                              data={"chat_id": CHAT_ID}, files={"photo": photo})
            print("Telegram sent!")
        except Exception as e:
            print(f"Telegram error: {e}")
    threading.Thread(target=run, daemon=True).start()