import os, random, time, numpy as np, serial
import win32com.client  # ✅ reliable Windows TTS
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# ---------------- Configuration ----------------
MODEL_PATH = r"C:\Users\Mubarak\OneDrive\Desktop\SMARTSTROKE\stroke_cnn_model.h5"
DATASET_DIR = r"C:\Users\Mubarak\OneDrive\Desktop\SMARTSTROKE\archive (4)\brain_data_organised"
NORMAL_DIR = os.path.join(DATASET_DIR, "Normal")
STROKE_DIR = os.path.join(DATASET_DIR, "Stroke")

SERIAL_PORT = 'COM3'   # change if needed
BAUD_RATE = 9600
DELAY_BETWEEN_IMAGES = 5
# ------------------------------------------------

print("[INFO] Loading CNN model...")
model = load_model(MODEL_PATH)
print("[INFO] Model loaded successfully.")

# Initialize Arduino serial
arduino = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
time.sleep(2)
print(f"[INFO] Connected to Arduino on {SERIAL_PORT}")

# Initialize voice engine (Windows SAPI)
speaker = win32com.client.Dispatch("SAPI.SpVoice")
speaker.Rate = 0  # 0 = normal, -1 slower, +1 faster
speaker.Volume = 100

def speak(text):
    """Speak one sentence using Windows voice."""
    print(f"[VOICE] {text}")
    speaker.Speak(text)

def send_and_wait(cmd, timeout=25):
    """Send a command to Arduino and wait for DONE."""
    arduino.reset_input_buffer()
    arduino.write((cmd + "\n").encode())
    t0 = time.time()
    while True:
        line = arduino.readline().decode(errors='ignore').strip()
        if "DONE" in line:
            print(f"[ARDUINO] {line}")
            break
        if time.time() - t0 > timeout:
            print(f"[WARN] Timeout waiting for {cmd}")
            break

def rehab_sequence():
    """Sequential voice-guided robotic rehabilitation"""
    steps = [
        ("Raise your arm slowly and hold for five seconds.", "R1"),
        ("Now lower your arm gently.", "R2"),
        ("Open and close your hand three times.", "R3"),
        ("Rotate your wrist slowly left and right.", "R4"),
        ("Relax your arm. Rehabilitation complete.", "R5")
    ]

    for phrase, cmd in steps:
        speak(phrase)           # Voice first
        send_and_wait(cmd)      # Then arm movement
        time.sleep(1)

    speak("Therapy session completed successfully.")

def predict_and_act():
    """Pick an image, predict with CNN, and act accordingly"""
    folder = random.choice([NORMAL_DIR, STROKE_DIR])
    files = [f for f in os.listdir(folder) if f.lower().endswith(('.jpg','.jpeg','.png'))]
    if not files:
        return

    img_name = random.choice(files)
    img_path = os.path.join(folder, img_name)

    # preprocess image
    img = image.load_img(img_path, target_size=(64,64))
    arr = np.expand_dims(image.img_to_array(img), axis=0) / 255.0

    prob = model.predict(arr, verbose=0)[0][0]

    if prob > 0.5:
        print(f"\n⚡ Stroke detected in {img_name}")
        arduino.write(b"S\n")
        speak("Stroke detected. Starting rehabilitation therapy.")
        rehab_sequence()
    else:
        print(f"\n🧠 Normal condition in {img_name}")
        arduino.write(b"N\n")
        speak("No stroke detected. Everything is normal.")

print("\n[INFO] Continuous stroke detection started...\n")
try:
    while True:
        predict_and_act()
        time.sleep(DELAY_BETWEEN_IMAGES)
except KeyboardInterrupt:
    print("\n[INFO] Program stopped by user.")
finally:
    arduino.close()
    print("[INFO] Serial connection closed.")
