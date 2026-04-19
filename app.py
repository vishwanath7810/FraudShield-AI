from flask import Flask, request, render_template
import pickle
import numpy as np
import os

# =========================
# APP CONFIG
# =========================
app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

# =========================
# LOAD MODEL
# =========================
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# =========================
# TRANSACTION TYPE MAP
# =========================
TYPE_MAP = {
    "CASH_IN": 0,
    "CASH_OUT": 1,
    "DEBIT": 2,
    "PAYMENT": 3,
    "TRANSFER": 4
}

# =========================
# HOME PAGE
# =========================
@app.route("/")
def home():
    return render_template("home.html")


# =========================
# PREDICT PAGE
# =========================
@app.route("/predict")
def predict():
    return render_template("predict.html")


# =========================
# DOCS PAGE
# =========================
@app.route("/docs")
def docs():
    return render_template("docs.html")


# =========================
# SUBMIT FORM
# =========================
@app.route("/submit", methods=["POST"])
def submit():

    try:
        raw_type = request.form.get("type", "").strip()

        if raw_type == "":
            raise ValueError("Transaction Type Required")

        if raw_type in TYPE_MAP:
            type_val = TYPE_MAP[raw_type]
        else:
            type_val = int(raw_type)

        step = float(request.form["step"])
        amount = float(request.form["amount"])
        oldbalanceOrg = float(request.form["oldbalanceOrg"])
        newbalanceOrig = float(request.form["newbalanceOrig"])
        oldbalanceDest = float(request.form["oldbalanceDest"])
        newbalanceDest = float(request.form["newbalanceDest"])
        isFlaggedFraud = float(request.form.get("isFlaggedFraud", 0))

        if step < 1:
            raise ValueError("Step must be >= 1")

        if amount <= 0:
            raise ValueError("Amount must be > 0")

        balances = [
            oldbalanceOrg,
            newbalanceOrig,
            oldbalanceDest,
            newbalanceDest
        ]

        if any(v < 0 for v in balances):
            raise ValueError("Balance cannot be negative")

        features = np.array([[
            step,
            type_val,
            amount,
            oldbalanceOrg,
            newbalanceOrig,
            oldbalanceDest,
            newbalanceDest,
            isFlaggedFraud
        ]])

        prediction = model.predict(features)[0]

        confidence = None
        if hasattr(model, "predict_proba"):
            confidence = round(
                np.max(model.predict_proba(features)) * 100, 2
            )

        if prediction == 1:
            result = "⚠ Fraudulent Transaction Detected"
            result_class = "fraud"
        else:
            result = "✅ Transaction is Legitimate"
            result_class = "safe"

        return render_template(
            "submit.html",
            result=result,
            result_class=result_class,
            confidence=confidence
        )

    except Exception as e:
        return render_template(
            "submit.html",
            result=f"⚠ {str(e)}",
            result_class="error",
            confidence=None
        )


# =========================
# RUN APP
# =========================
if __name__ == "__main__":
    app.run(debug=True)