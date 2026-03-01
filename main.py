import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import os

# =========================
# SETTINGS
# =========================
DATA_DIR = "Train"
IMG_SIZE = (32, 32)
BATCH_SIZE = 32
EPOCHS = 10

print("Current Working Directory:", os.getcwd())
print("Loading dataset from:", DATA_DIR)

# =========================
# LOAD DATASET
# =========================
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

class_names = train_ds.class_names
print("Classes:", class_names)

# =========================
# NORMALIZATION
# =========================
normalization_layer = layers.Rescaling(1./255)

train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
val_ds = val_ds.map(lambda x, y: (normalization_layer(x), y))

train_ds = train_ds.prefetch(buffer_size=tf.data.AUTOTUNE)
val_ds = val_ds.prefetch(buffer_size=tf.data.AUTOTUNE)

# =========================
# CNN MODEL
# =========================
model = models.Sequential([
    layers.Input(shape=(32, 32, 3)),

    layers.Conv2D(32, 3, activation='relu'),
    layers.MaxPooling2D(),

    layers.Conv2D(64, 3, activation='relu'),
    layers.MaxPooling2D(),

    layers.Conv2D(128, 3, activation='relu'),
    layers.MaxPooling2D(),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(len(class_names), activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# =========================
# TRAIN MODEL
# =========================
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS
)

# =========================
# SAVE MODEL
# =========================
model.save("traffic_sign_model.keras")
print("Model saved successfully!")

# =========================
# CLASS NAME MAPPING
# =========================
class_name_map = {
    "0": "Speed Limit 20",
    "1": "Speed Limit 30",
    "2": "Speed Limit 50",
    "3": "Speed Limit 60",
    "4": "Speed Limit 70",
    "5": "Speed Limit 80",
    "6": "End Speed Limit 80",
    "7": "Speed Limit 100",
    "8": "Speed Limit 120",
    "9": "No Passing",
    "10": "No Passing >3.5t",
    "11": "Right-of-Way at Intersection",
    "12": "Priority Road",
    "13": "Yield",
    "14": "Stop",
    "15": "No Vehicles",
    "16": "Vehicles >3.5t Prohibited",
    "17": "No Entry",
    "18": "General Caution",
    "19": "Dangerous Curve Left",
    "20": "Dangerous Curve Right",
    "21": "Double Curve",
    "22": "Bumpy Road",
    "23": "Slippery Road",
    "24": "Road Narrows",
    "25": "Road Work",
    "26": "Traffic Signals",
    "27": "Pedestrians",
    "28": "Children Crossing",
    "29": "Bicycles Crossing",
    "30": "Beware of Ice/Snow",
    "31": "Wild Animals Crossing",
    "32": "End Speed + Passing Limits",
    "33": "Turn Right Ahead",
    "34": "Turn Left Ahead",
    "35": "Ahead Only",
    "36": "Go Straight or Right",
    "37": "Go Straight or Left",
    "38": "Keep Right",
    "39": "Keep Left",
    "40": "Roundabout Mandatory",
    "41": "End of No Passing",
    "42": "End No Passing >3.5t"
}

# =========================
# TEST MULTIPLE IMAGES (FIXED PATH)
# =========================
print("\nTesting images from test folder...")

TEST_DIR = "test"

image_files = [
    file for file in os.listdir(TEST_DIR)
    if file.lower().endswith((".jpg", ".jpeg", ".png"))
]

if len(image_files) == 0:
    print("No JPG/PNG images found in test folder.")

else:
    total = len(image_files)

    for file in image_files:

        test_image_path = os.path.join(TEST_DIR, file)
        img = tf.keras.utils.load_img(test_image_path, target_size=IMG_SIZE)
        img_array = tf.keras.utils.img_to_array(img)
        img_array = img_array / 255.0
        img_array = tf.expand_dims(img_array, 0)

        prediction = model.predict(img_array, verbose=0)
        predicted_index = tf.argmax(prediction[0]).numpy()
        confidence = float(tf.reduce_max(prediction[0])) * 100

        predicted_folder = class_names[predicted_index]
        predicted_name = class_name_map[predicted_folder]

        print(f"{file} → Class {predicted_folder} : {predicted_name} ({round(confidence, 2)}%)")

        plt.imshow(img)
        plt.title(f"{file}\nClass {predicted_folder}: {predicted_name}")
        plt.axis("off")
        plt.show()

    print("\nTotal Tested:", total)