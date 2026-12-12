from flask import Flask, request, jsonify, render_template
import joblib, numpy as np, os

app = Flask(__name__)
MODEL_DIR = 'model'

try:
    model = joblib.load(os.path.join(MODEL_DIR, 'diabetes_model.pkl'))
    scaler = joblib.load(os.path.join(MODEL_DIR, 'scaler.pkl'))
    feature_order = joblib.load(os.path.join(MODEL_DIR, 'feature_order.pkl'))
    print("✅ Model artifacts loaded.")
except Exception as e:
    print(f"❌ Load Error: {e}"); model = scaler = feature_order = None

@app.route('/')
def home(): return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not model: return jsonify({'error':'Model not loaded'}), 500
    try:
        data = request.get_json(force=True)
        if not all(f in data for f in feature_order): return jsonify({'error':'Missing fields'}), 400
        arr = np.array([[data[f] for f in feature_order]])
        arr_s = scaler.transform(arr)
        pred = int(model.predict(arr_s)[0])
        prob = round(float(model.predict_proba(arr_s)[0][1]) * 100, 2)
        return jsonify({'prediction': pred, 'probability': prob, 'label': 'High Risk' if pred else 'Low Risk'})
    except Exception as e:
        print(f"🔥 Error: {e}"); return jsonify({'error':'Prediction failed'}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
