import os
import random
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Load your trained model
model = load_model("stroke_cnn_model.h5")

# Dataset paths
DATASET_DIR = r"C:\Users\Mubarak\OneDrive\Desktop\SMARTSTROKE\archive (4)\brain_data_organised"
NORMAL_DIR = os.path.join(DATASET_DIR, "Normal")
STROKE_DIR = os.path.join(DATASET_DIR, "Stroke")

def predict_random_images(n=5):
    for _ in range(n):
        folder = random.choice([NORMAL_DIR, STROKE_DIR])
        img_name = random.choice(os.listdir(folder))
        img_path = os.path.join(folder, img_name)

        # Load and preprocess
        img = image.load_img(img_path, target_size=(64,64))
        img_array = np.expand_dims(image.img_to_array(img), axis=0)/255.0

        # Predict
        pred = model.predict(img_array, verbose=0)[0][0]
        label = "Stroke" if pred > 0.5 else "Normal"
        print(f"{img_name}: {label} ({pred:.2f})")

# Run predictions on 5 random images
predict_random_images(5)
