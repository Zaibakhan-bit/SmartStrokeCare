import os
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow import keras

# ===============================
# 1. Dataset Path
# ===============================
DATASET_DIR = r"C:\Users\Mubarak\OneDrive\Desktop\SMARTSTROKE\archive (4)\Brain_Data_Organised"

# Check dataset balance
normal_count = len(os.listdir(os.path.join(DATASET_DIR, "Normal")))
stroke_count = len(os.listdir(os.path.join(DATASET_DIR, "Stroke")))

print("🧠 Normal images:", normal_count)
print("⚡ Stroke images:", stroke_count)

# ===============================
# 2. Data Loading (New Way in Keras 3)
# ===============================
img_size = (64, 64)
batch_size = 32

train_data = keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    labels="inferred",
    label_mode="binary",
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=img_size,
    batch_size=batch_size
)

val_data = keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    labels="inferred",
    label_mode="binary",
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=img_size,
    batch_size=batch_size
)

# Normalize pixel values
normalization_layer = tf.keras.layers.Rescaling(1./255)
train_data = train_data.map(lambda x, y: (normalization_layer(x), y))
val_data = val_data.map(lambda x, y: (normalization_layer(x), y))

# ===============================
# 3. Build CNN Model
# ===============================
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(64, 64, 3)),
    MaxPooling2D(pool_size=(2, 2)),

    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(pool_size=(2, 2)),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

# ===============================
# 4. Train the Model
# ===============================
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=10
)

# ===============================
# 5. Save the Model
# ===============================
model.save("stroke_cnn_model.h5")       # legacy format
model.save("stroke_cnn_model.keras")    # recommended format

print("✅ Model training complete and saved successfully!")
