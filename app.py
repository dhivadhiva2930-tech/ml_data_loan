from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Load pickle file
with open("model/loan_dt_model.pkl", "rb") as file:
    data = pickle.load(file)

model_dt = data["model"]
scaler = data["scaler"]
columns = data["columns"]


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        input_data = pd.DataFrame([{
            "person_age": float(request.form["person_age"]),
            "person_gender": request.form["person_gender"],
            "person_education": request.form["person_education"],
            "person_income": float(request.form["person_income"]),
            "person_emp_exp": int(request.form["person_emp_exp"]),
            "person_home_ownership": request.form["person_home_ownership"],
            "loan_amnt": float(request.form["loan_amnt"]),
            "loan_intent": request.form["loan_intent"],
            "loan_int_rate": float(request.form["loan_int_rate"]),
            "loan_percent_income": float(request.form["loan_percent_income"]),
            "cb_person_cred_hist_length": float(request.form["cb_person_cred_hist_length"]),
            "credit_score": int(request.form["credit_score"]),
            "previous_loan_defaults_on_file": request.form["previous_loan_defaults_on_file"]
        }])

        # Same preprocessing like training
        input_encoded = pd.get_dummies(input_data, drop_first=True)

        # Match training columns
        input_encoded = input_encoded.reindex(columns=columns, fill_value=0)

        # Scaling
        input_scaled = scaler.transform(input_encoded)

        # Predict
        prediction = model_dt.predict(input_scaled)[0]

        if int(prediction) == 1:
            result = "Prediction: Loan Status = 1"
        else:
            result = "Prediction: Loan Status = 0"

        return render_template("index.html", prediction=result)

    except Exception as e:
        return render_template("index.html", prediction="Error: " + str(e))


if __name__ == "__main__":
    app.run(debug=True)