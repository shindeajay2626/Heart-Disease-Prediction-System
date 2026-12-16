from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np

app = Flask(__name__)

# Load your trained model
# Ensure your model supports .predict_proba()
try:
    model = pickle.load(open("model.pkl", "rb"))
except FileNotFoundError:
    print("Error: model.pkl not found. Please ensure the model file is in the same directory.")

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json
        features = data['features']
        
        # Prepare feature list for model (ordering must match training)
        input_data = [
            float(features['age']),
            float(features['sex']),
            float(features['cp']),
            float(features['trestbps']),
            float(features['chol']),
            float(features['fbs']),
            float(features['restecg']),
            float(features['thalach']),
            float(features['exang']),
            float(features['oldpeak']),
            float(features['slope']),
            float(features['ca']),
            float(features['thal'])
        ]

        # 1. Get Probability
        # probabilities[0] = No Risk, probabilities[1] = Risk
        probabilities = model.predict_proba([input_data])[0]
        risk_percentage = round(probabilities[1] * 100, 2)

        # 2. Get Binary Class
        prediction = model.predict([input_data])[0]

        return jsonify({
            "success": True,
            "name": data['name'],
            "percentage": risk_percentage,
            "prediction": int(prediction)
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400

if __name__ == "__main__":
    app.run(debug=True)