from pathlib import Path
import joblib
import pandas as pd

from flask import Flask, request


app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "student_random_forest_classifier_model.pkl"
)

model = joblib.load(MODEL_PATH)


# Features used during training
numeric_features = [
    "age",
    "Medu",
    "Fedu",
    "traveltime",
    "studytime",
    "failures",
    "famrel",
    "freetime",
    "goout",
    "Dalc",
    "Walc",
    "health",
    "absences"
]

categorical_features = [
    "school",
    "sex",
    "address",
    "famsize",
    "Pstatus",
    "Mjob",
    "Fjob",
    "reason",
    "guardian",
    "schoolsup",
    "famsup",
    "paid",
    "activities",
    "nursery",
    "higher",
    "internet",
    "romantic"
]

required_fields = numeric_features + categorical_features


@app.route("/health")
def home():
    return {
        "status": "Student Performance Random Forest Classification AI service healthy"
    }, 200


@app.route("/api/predict", methods=["POST"])
def predict():

    data = request.get_json(silent=True)

    # Data validation
    if not isinstance(data, dict):
        return {
            "error": "Missing or invalid request body"
        }, 400

    missing_fields = [
        field
        for field in required_fields
        if field not in data
    ]

    if missing_fields:
        return {
            "error": f"Missing required field/s: {', '.join(missing_fields)}"
        }, 400

    try:

        # Create DataFrame using the same
        # feature names used during training
        df = pd.DataFrame([{
            field: data[field]
            for field in required_fields
        }])

        # Make prediction
        prediction = int(model.predict(df)[0])

        probabilities = model.predict_proba(df)[0]

        # Get probability of passing
        classes = list(model.classes_)
        pass_probability = float(
            probabilities[classes.index(1)]
        )

        # Classification result
        result = "Pass" if prediction == 1 else "Fail"

    except (ValueError, TypeError) as e:

        return {
            "error": f"Invalid input data: {e}"
        }, 400

    except Exception as e:

        return {
            "error": f"Prediction failed: {e}"
        }, 500

    return {
        "prediction": prediction,
        "classification": result,
        "pass_probability": round(pass_probability, 4),
        "pass_probability_percentage": round(pass_probability * 100, 2)
    }, 200