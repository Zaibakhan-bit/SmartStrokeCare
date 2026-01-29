import os
import pandas as pd
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import serial_helper
import time

# ==========================
# 1️⃣ Load CNN Model
# ==========================
MODEL_PATH = "stroke_cnn_model.h5"
model = tf.keras.models.load_model(MODEL_PATH)

# ==========================
# 2️⃣ Connect to Arduino
# ==========================
arduino = serial_helper.Serial("COM3", 9600)   # Change COM port if needed
time.sleep(2)

# ==========================
# 3️⃣ Load CSV Data
# ==========================
CSV_FILE = "vital_signs.csv"
df = pd.read_csv(CSV_FILE)

TEMP_THRESHOLD = 100.4
PULSE_THRESHOLD = 100

# ==========================
# 4️⃣ CNN Prediction Function
# ==========================
def predict_from_image(img_path):
    img = image.load_img(img_path, target_size=(128, 128))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    pred = model.predict(img_array, verbose=0)
    return "Stroke" if pred[0][0] > 0.5 else "Normal"

# ==========================
# 5️⃣ Main Loop
# ==========================
TEST_IMAGE = "test.jpg"  # ⚠️ Place your MRI/CT scan image in this location

if not os.path.exists(TEST_IMAGE):
    raise FileNotFoundError(f"⚠️ Test image not found at {TEST_IMAGE}")

for i, row in df.iterrows():
    pulse = float(row["pulse"])
    temp = float(row["temp"])

    cnn_result = predict_from_image(TEST_IMAGE)

    # Fusion logic
    if (cnn_result == "Stroke") or (temp > TEMP_THRESHOLD) or (pulse > PULSE_THRESHOLD):
        print(f"🚨 Stroke Detected | CNN={cnn_result}, Temp={temp}, Pulse={pulse}")
        arduino.write(b'S')   # 'S' = Stroke alert
        time.sleep(10)        # Arduino therapy routine time
    else:
        print(f"✅ Normal | CNN={cnn_result}, Temp={temp}, Pulse={pulse}")
        arduino.write(b'N')   # 'N' = Normal
        time.sleep(3)
