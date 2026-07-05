from flask import Flask, render_template, request
import pandas as pd
import joblib
import traceback

app = Flask(__name__)

# ==================================
# Load Model, Scaler and Encoders
# ==================================
model = joblib.load("models/credit_card_model.pkl")
scaler = joblib.load("models/scaler.pkl")
encoders = joblib.load("models/label_encoders.pkl")


# ==================================
# Home Page
# ==================================
@app.route("/")
def home():
    return render_template("index.html")


# ==================================
# Prediction
# ==================================
@app.route("/predict", methods=["POST"])
def predict():

    try:

        # ==================================
        # Read Form Data
        # ==================================

        ID = int(request.form.get("ID"))

        CODE_GENDER = request.form.get("CODE_GENDER")
        FLAG_OWN_CAR = request.form.get("FLAG_OWN_CAR")
        FLAG_OWN_REALTY = request.form.get("FLAG_OWN_REALTY")

        CNT_CHILDREN = int(request.form.get("CNT_CHILDREN"))

        AMT_INCOME_TOTAL = float(request.form.get("AMT_INCOME_TOTAL"))

        NAME_INCOME_TYPE = request.form.get("NAME_INCOME_TYPE")
        NAME_EDUCATION_TYPE = request.form.get("NAME_EDUCATION_TYPE")
        NAME_FAMILY_STATUS = request.form.get("NAME_FAMILY_STATUS")
        NAME_HOUSING_TYPE = request.form.get("NAME_HOUSING_TYPE")

        AGE = int(request.form.get("AGE"))
        YEARS_EMPLOYED = int(request.form.get("YEARS_EMPLOYED"))

        DAYS_BIRTH = -(AGE * 365)
        DAYS_EMPLOYED = -(YEARS_EMPLOYED * 365)

        FLAG_MOBIL = int(request.form.get("FLAG_MOBIL"))
        FLAG_WORK_PHONE = int(request.form.get("FLAG_WORK_PHONE"))
        FLAG_PHONE = int(request.form.get("FLAG_PHONE"))
        FLAG_EMAIL = int(request.form.get("FLAG_EMAIL"))

        OCCUPATION_TYPE = request.form.get("OCCUPATION_TYPE")

        CNT_FAM_MEMBERS = float(request.form.get("CNT_FAM_MEMBERS"))

        MONTHS_BALANCE = int(request.form.get("MONTHS_BALANCE"))

        # ==================================
        # Encode Categorical Variables
        # ==================================

        CODE_GENDER = encoders["CODE_GENDER"].transform([CODE_GENDER])[0]

        FLAG_OWN_CAR = encoders["FLAG_OWN_CAR"].transform([FLAG_OWN_CAR])[0]

        FLAG_OWN_REALTY = encoders["FLAG_OWN_REALTY"].transform([FLAG_OWN_REALTY])[0]

        NAME_INCOME_TYPE = encoders["NAME_INCOME_TYPE"].transform([NAME_INCOME_TYPE])[0]

        NAME_EDUCATION_TYPE = encoders["NAME_EDUCATION_TYPE"].transform([NAME_EDUCATION_TYPE])[0]

        NAME_FAMILY_STATUS = encoders["NAME_FAMILY_STATUS"].transform([NAME_FAMILY_STATUS])[0]

        NAME_HOUSING_TYPE = encoders["NAME_HOUSING_TYPE"].transform([NAME_HOUSING_TYPE])[0]

        OCCUPATION_TYPE = encoders["OCCUPATION_TYPE"].transform([OCCUPATION_TYPE])[0]

        # ==================================
        # Create DataFrame
        # ==================================

        data = pd.DataFrame([[
            ID,
            CODE_GENDER,
            FLAG_OWN_CAR,
            FLAG_OWN_REALTY,
            CNT_CHILDREN,
            AMT_INCOME_TOTAL,
            NAME_INCOME_TYPE,
            NAME_EDUCATION_TYPE,
            NAME_FAMILY_STATUS,
            NAME_HOUSING_TYPE,
            DAYS_BIRTH,
            DAYS_EMPLOYED,
            FLAG_MOBIL,
            FLAG_WORK_PHONE,
            FLAG_PHONE,
            FLAG_EMAIL,
            OCCUPATION_TYPE,
            CNT_FAM_MEMBERS,
            MONTHS_BALANCE
        ]], columns=[
            "ID",
            "CODE_GENDER",
            "FLAG_OWN_CAR",
            "FLAG_OWN_REALTY",
            "CNT_CHILDREN",
            "AMT_INCOME_TOTAL",
            "NAME_INCOME_TYPE",
            "NAME_EDUCATION_TYPE",
            "NAME_FAMILY_STATUS",
            "NAME_HOUSING_TYPE",
            "DAYS_BIRTH",
            "DAYS_EMPLOYED",
            "FLAG_MOBIL",
            "FLAG_WORK_PHONE",
            "FLAG_PHONE",
            "FLAG_EMAIL",
            "OCCUPATION_TYPE",
            "CNT_FAM_MEMBERS",
            "MONTHS_BALANCE"
        ])

        # ==================================
        # Scale Data
        # ==================================

        data_scaled = scaler.transform(data)

        # ==================================
        # Business Rules
        # ==================================

        # Age Rule
        if AGE < 18:

            result = "❌ Credit Card Rejected"
            message = "Applicant must be at least 18 years old."
            risk = "Rejected"
            icon = "danger"

        # Income Rule 1
        elif AMT_INCOME_TOTAL < 180000:

            result = "❌ Credit Card Rejected"
            message = "Annual income is below ₹1,80,000."
            risk = "Rejected"
            icon = "danger"

        # Income Rule 2
        elif 180000 <= AMT_INCOME_TOTAL <= 360000:

            prediction = model.predict(data_scaled)[0]

            if prediction == 0:

                result = "⚠ Credit Card Approved"
                message = "Income falls in the Moderate Risk category."
                risk = "Moderate Risk"
                icon = "warning"

            else:

                result = "❌ Credit Card Rejected"
                message = "Machine Learning model predicts rejection."
                risk = "Rejected"
                icon = "danger"

        # Income Rule 3
        else:

            prediction = model.predict(data_scaled)[0]

            if prediction == 0:

                result = "✅ Credit Card Approved"
                message = "Income is above ₹3,60,000 and applicant satisfies the ML model."
                risk = "Low Risk"
                icon = "success"

            else:

                result = "❌ Credit Card Rejected"
                message = "Machine Learning model predicts rejection."
                risk = "Rejected"
                icon = "danger"

        # ==================================
        # Show Result
        # ==================================

        return render_template(
            "result.html",
            prediction=result,
            message=message,
            risk=risk,
            icon=icon
        )

    except Exception:
        traceback.print_exc()

        return render_template(
            "result.html",
            prediction="System Error",
            message=traceback.format_exc(),
            risk="N/A",
            icon="danger"
        )


# ==================================
# Run Flask App
# ==================================
if __name__ == "__main__":
    app.run(debug=True)