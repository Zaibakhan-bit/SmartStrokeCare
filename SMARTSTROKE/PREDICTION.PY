import os
import random
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Load the trained model
model = load_model("stroke_cnn_model.h5")

# Paths to your folders
DATASET_DIR = r"C:\Users\Mubarak\OneDrive\Desktop\SMARTSTROKE\archive (4)\brain_data_organised"
NORMAL_DIR = os.path.join(DATASET_DIR, "Normal")
STROKE_DIR = os.path.join(DATASET_DIR, "Stroke")

def predict_random_image():
    # Choose randomly from Normal or Stroke
    chosen_folder = random.choice([NORMAL_DIR, STROKE_DIR])

    # Pick a random image from that folder
    img_name = random.choice(os.listdir(chosen_folder))
    img_path = os.path.join(chosen_folder, img_name)

    print(f"🖼️ Testing on image: {img_path}")

    # Preprocess image
    img = image.load_img(img_path, target_size=(64, 64))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    # Prediction
    prediction = model.predict(img_array)
    if prediction[0][0] > 0.5:
        print("⚡ Prediction: Stroke")
    else:
        print("🧠 Prediction: Normal")

# Run once
predict_random_image()
