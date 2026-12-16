from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = [
            float(request.form['age']),
            float(request.form['sex']),
            float(request.form['cp']),
            float(request.form['trestbps']),
            float(request.form['chol']),
            float(request.form['fbs']),
            float(request.form['restecg']),
            float(request.form['thalach']),
            float(request.form['exang']),
            float(request.form['oldpeak']),
            float(request.form['slope']),
            float(request.form['ca']),
            float(request.form['thal'])
        ]

        final = np.array([data])

        pred = model.predict(final)[0]
        prob = model.predict_proba(final)[0][1] * 100

        if pred == 1:
            result = f"⚠️ High Risk ({prob:.2f}%)"
        else:
            result = f"✅ Low Risk ({prob:.2f}%)"

        return render_template("index.html", prediction_text=result, risk=prob)

    except Exception as e:
        return render_template("index.html", prediction_text="❌ Error: Fill all fields correctly")

if __name__ == "__main__":
    app.run(debug=True)