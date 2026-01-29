import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np

# Load trained model
model = tf.keras.models.load_model("stroke_cnn_model.h5")

# Define class names in the same order as training
class_names = ["Normal", "Ischemic", "Hemorrhagic"]

# Test image path
TEST_IMAGE = "test_images/sample1.jpg"  # change this

def predict_from_image(img_path):
    img = image.load_img(img_path, target_size=(128, 128))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    pred = model.predict(img_array, verbose=0)
    class_index = np.argmax(pred)
    return class_names[class_index]

result = predict_from_image(TEST_IMAGE)
print(f"🧾 Prediction: {result}")
