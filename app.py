from flask import Flask, render_template, request, redirect, url_for, session
import tensorflow as tf
import numpy as np
import os

app = Flask(__name__)
app.secret_key = "supersecretkey"

IMG_SIZE = (32, 32)
UPLOAD_FOLDER = os.path.join("static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

model = tf.keras.models.load_model("traffic_sign_model.keras")

train_ds = tf.keras.utils.image_dataset_from_directory(
    "Train",
    image_size=IMG_SIZE,
    batch_size=32
)
class_names = train_ds.class_names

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

@app.route("/", methods=["GET", "POST"])
def index():

    if request.method == "POST":

        file = request.files["image"]

        if file.filename == "":
            return redirect(url_for("index"))

        filepath = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(filepath)

        img = tf.keras.utils.load_img(filepath, target_size=IMG_SIZE)
        img_array = tf.keras.utils.img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        prediction = model.predict(img_array, verbose=0)
        predicted_index = np.argmax(prediction[0])

        predicted_folder = class_names[predicted_index]
        predicted_name = class_name_map[predicted_folder]

        # Store result in session (NO confidence)
        session["image"] = file.filename
        session["prediction"] = f"Class {predicted_folder}: {predicted_name}"

        return redirect(url_for("index"))

    # GET request
    image = session.pop("image", None)
    prediction = session.pop("prediction", None)

    image_path = None
    if image:
        image_path = url_for("static", filename=f"uploads/{image}")

    return render_template(
        "index.html",
        prediction=prediction,
        image_path=image_path
    )

if __name__ == "__main__":
    app.run(debug=True)