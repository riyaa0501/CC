from flask import Flask, request, jsonify
import pandas as pd
import joblib

app = Flask(__name__)

# Load model and encoders
model = joblib.load("model/model.pkl")
encoders = joblib.load("model/encoders.pkl")


@app.route("/")
def home():
    # Demo change for CI/CD pipeline
    return "Bank Marketing API Version 2"


@app.route("/predict", methods=["POST"])
def predict():

    data = request.json

    input_df = pd.DataFrame([data])

    # Encode categorical columns
    for column in input_df.columns:
        if column in encoders:
            input_df[column] = encoders[column].transform(
                input_df[column]
            )

    prediction = model.predict(input_df)[0]

    result = "Will Subscribe" if prediction == 1 else "Will Not Subscribe"

    return jsonify({
        "prediction": result
    })


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )