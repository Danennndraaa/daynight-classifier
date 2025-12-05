import os
import numpy as np
import cv2
import pickle
import tensorflow as tf
from flask import Flask, request, render_template_string
from skimage.feature import hog
import base64

app = Flask(__name__)

# Load Model & Scaler
MODEL_PATH = 'day_night_model.h5'
SCALER_PATH = 'scaler.pkl'

try:
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(SCALER_PATH, 'rb') as f:
        scaler = pickle.load(f)
    print("✅ System Loaded Successfully")
except Exception as e:
    print(f"❌ Error loading system: {e}")


def preprocess_image(image_bytes):
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    img = cv2.resize(img, (256, 256))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    hog_feat = hog(gray, orientations=9, pixels_per_cell=(8,8),
                   cells_per_block=(2,2), block_norm='L2-Hys',
                   visualize=False, feature_vector=True)

    return scaler.transform(hog_feat.reshape(1, -1))


@app.route('/', methods=['GET'])
def home():
    return render_template_string("""
    <div style="text-align:center; padding:50px;">
        <h1>⛅ Day vs Night Classifier 🌑</h1>

        <form action="/predict" method="post" enctype="multipart/form-data">

            <input type="file" name="file" id="fileInput" required accept="image/*"><br><br>

            <!-- Preview Image -->
            <img id="preview" src="#" style="display:none; width:300px; border-radius:8px;"/><br><br>

            <button type="submit">Prediksi</button>
        </form>
    </div>

    <script>
        const input = document.getElementById('fileInput');
        const preview = document.getElementById('preview');

        input.onchange = evt => {
            const [file] = input.files;
            if (file) {
                preview.src = URL.createObjectURL(file);
                preview.style.display = "block";
            }
        }
    </script>
    """)


@app.route('/predict', methods=['POST'])
def predict():
    try:
        file = request.files['file']
        image_bytes = file.read()

        # Preprocess & model prediction
        data = preprocess_image(image_bytes)
        prob = model.predict(data)[0][0]

        label = "Day (Siang)" if prob > 0.5 else "Night (Malam)"
        confidence = prob if prob > 0.5 else (1 - prob)

        # Convert uploaded image to base64 for display
        encoded = base64.b64encode(image_bytes).decode('utf-8')

        return render_template_string(f"""
            <div style="text-align:center; padding:40px;">
                <h2>Hasil Prediksi</h2>
                <img src="data:image/jpeg;base64,{encoded}" style="width:350px; border-radius:10px;"/><br><br>
                
                <h3>Label: {label}</h3>
                <h3>Confidence: {confidence*100:.2f}%</h3>

                <br><br>
                <a href="/" style="font-size:18px;">🔙 Kembali</a>
            </div>
        """)

    except Exception as e:
        return f"Error: {e}"


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=7860)
