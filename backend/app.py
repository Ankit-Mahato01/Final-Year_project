from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
import os

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(os.path.join(BASE_DIR, "model.pkl"))
vectorizer = joblib.load(os.path.join(BASE_DIR, "vectorizer.pkl"))

medicine_df = pd.read_csv(os.path.join(BASE_DIR, "medicine.csv"))
remedy_df = pd.read_csv(os.path.join(BASE_DIR, "home_remedy.csv"))

medicine_df["Disease"] = medicine_df["Disease"].str.lower().str.strip()
remedy_df["Disease"] = remedy_df["Disease"].str.lower().str.strip()

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)
    symptoms = data.get("symptoms", "").strip()

    if len(symptoms.split()) < 3:
        return jsonify({"error": "Enter at least 3 symptoms"}), 400

    X = vectorizer.transform([symptoms])
    disease = model.predict(X)[0].lower().strip()

    meds = medicine_df[medicine_df["Disease"] == disease]
    remedies = remedy_df[remedy_df["Disease"] == disease]

    medicines = meds.iloc[0, 1:].dropna().tolist() if not meds.empty else []
    home_remedies = remedies.iloc[0, 1:].dropna().tolist() if not remedies.empty else []

    return jsonify({
        "disease": disease.title(),
        "medicines": medicines,
        "home_remedies": home_remedies,
        "disclaimer": "This is not a medical prescription. Consult a doctor."
    })

if __name__ == "__main__":
    app.run(debug=True)