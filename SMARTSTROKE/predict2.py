import os
import random
import time
import numpy as np                     # ✅ Added import
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import serial
import pyttsx3                         # ✅ Optional: for voice output

# -------------------------------
# Load CNN model
# -------------------------------
MODEL_PATH = r"C:\Users\Mubarak\OneDrive\Desktop\SMARTSTROKE\stroke_cnn_model.h5"
print("[INFO] Loading model...")
model = load_model(MODEL_PATH)
print("[INFO] Model loaded successfully.")

# -------------------------------
# Initialize Arduino
# -------------------------------
ARDUINO_PORT = 'COM3'    # ⚠️ change if needed
try:
    arduino = serial.Serial(ARDUINO_PORT, 9600, timeout=1)
    time.sleep(2)
    print(f"[INFO] Connected to Arduino on {ARDUINO_PORT}")
except Exception as e:
    print(f"[ERROR] Could not open serial port: {e}")
    arduino = None

# -------------------------------
# Dataset directories
# -------------------------------
DATASET_DIR = r"C:\Users\Mubarak\OneDrive\Desktop\SMARTSTROKE\archive (4)\brain_data_organised"
NORMAL_DIR = os.path.join(DATASET_DIR, "Normal")
STROKE_DIR = os.path.join(DATASET_DIR, "Stroke")

# -------------------------------
# Initialize voice engine (optional)
# -------------------------------
engine = pyttsx3.init()
engine.setProperty('rate', 150)
engine.setProperty('volume', 1.0)

def speak(text):
    print(f"[VOICE] {text}")
    try:
        engine.say(text)
        engine.runAndWait()
    except Exception:
        pass  # skip if TTS not available

# -------------------------------
# Prediction and send to Arduino
# -------------------------------
def predict_and_send():
    folder = random.choice([NORMAL_DIR, STROKE_DIR])
    files = [f for f in os.listdir(folder) if f.lower().endswith(('.jpg','.jpeg','.png'))]
    if not files:
        print(f"[WARN] No images in {folder}")
        return

    img_name = random.choice(files)
    img_path = os.path.join(folder, img_name)

    # Preprocess
    img = image.load_img(img_path, target_size=(64,64))
    img_array = np.expand_dims(image.img_to_array(img), axis=0) / 255.0

    # Predict
    pred = model.predict(img_array, verbose=0)[0][0]
    label = "Stroke" if pred > 0.5 else "Normal"

    # Print + Speak
    print(f"\n🖼️ {img_name} → {label} ({pred:.2f})")
    speak(f"{label} condition detected")

    # Send result to Arduino
    if arduino:
        if label == "Stroke":
            arduino.write(b'S')   # S = Stroke
        else:
            arduino.write(b'N')   # N = Normal
    else:
        print("[WARN] Arduino not connected")

# -------------------------------
# Continuous loop
# -------------------------------
print("\n[INFO] Starting continuous stroke detection loop...\n")
try:
    while True:
        predict_and_send()
        time.sleep(5)   # wait before next image
except KeyboardInterrupt:
    print("\n[INFO] Stopped by user.")
finally:
    if arduino:
        arduino.close()
        print("[INFO] Serial connection closed.")
