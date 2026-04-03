from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)


with open("models/ml1.pkl", "rb") as f:
    model = pickle.load(f)

with open("encoders/enc1.pkl", "rb") as f:
    enc1 = pickle.load(f)

with open("encoders/enc2.pkl", "rb") as f:
    enc2 = pickle.load(f)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        age = int(request.form["age"])
        income = float(request.form["income"])
        loan_amount = float(request.form["loan_amount"])
        credit_score = int(request.form["credit_score"])
        employment = request.form["employment"]
        dependents = int(request.form["dependents"])

        employment_encoded = enc1.transform([employment])[0]

        input_data = np.array([[age, income, loan_amount, credit_score, employment_encoded, dependents]])

        prediction = model.predict(input_data)
        result = enc2.inverse_transform(prediction)[0]

        return render_template("index.html", prediction_text=f"Loan Status: {result}")

    except Exception as e:
        return render_template("index.html", prediction_text=f"Error: {str(e)}")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)