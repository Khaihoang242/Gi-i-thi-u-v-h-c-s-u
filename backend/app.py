from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer
from PIL import Image
app = Flask(__name__)
CORS(app)

# Load models
cnn_model = load_model("cnn_model.h5")
ann_model = load_model("ann_model.h5")
rnn_model = load_model("rnn_model.h5")

# Tokenizer cho RNN
tokenizer = Tokenizer(num_words=5000)
max_len = 20

# ================= CNN =================
@app.route('/predict-cnn', methods=['POST'])
def predict_cnn():
    if 'file' not in request.files:
        return jsonify({"result": "No file uploaded"})

    file = request.files['file']

    if file.filename == '':
        return jsonify({"result": "Empty file"})

    # 👉 FIX Ở ĐÂY
    img = Image.open(file.stream).resize((32, 32))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    pred = cnn_model.predict(img_array)
    result = "Dog" if pred[0][0] > 0.5 else "Cat"

    return jsonify({"result": result})

# ================= RNN =================
@app.route('/predict-rnn', methods=['POST'])
def predict_rnn():
    text = request.json.get("text")

    seq = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(seq, maxlen=max_len)

    pred = rnn_model.predict(padded)
    result = "Positive" if pred[0][0] > 0.5 else "Negative"

    return jsonify({"result": result})

# ================= ANN =================
@app.route('/predict-ann', methods=['POST'])
def predict_ann():
    data = request.json

    features = np.array([[data['age'], data['income']]])
    pred = ann_model.predict(features)

    result = "Buy" if pred[0][0] > 0.5 else "Not Buy"

    return jsonify({"result": result})

if __name__ == '__main__':
    app.run(debug=True)