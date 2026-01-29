import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import test_serial
import time


# Load the trained model
model = tf.keras.models.load_model("stroke_cnn_model.h5")

# Connect to Arduino (change COM3 → your Arduino port, e.g. COM4 or COM5)
arduino = test_serial.Serial('COM3', 9600)
time.sleep(2)  # wait for connection

def predict_image(img_path):
    img = image.load_img(img_path, target_size=(64, 64))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    prediction = model.predict(img_array)
    result = "Normal" if prediction[0][0] < 0.5 else "Stroke"

    print(f"\n🧪 Testing on image: {img_path}")
    print(f"🔮 Prediction: {result}")

    # Send signal to Arduino
    if result == "Stroke":
        arduino.write(b'1')   # send '1' for Stroke
    else:
        arduino.write(b'0')   # send '0' for Normal

    return result

# Test multiple images
test_images = [
    r"archive (4)\brain_data_organised\Normal\127 (30).jpg",
    r"archive (4)\brain_data_organised\Stroke\66 (41).jpg"
]

for img_path in test_images:
    predict_image(img_path)

arduino.close()
