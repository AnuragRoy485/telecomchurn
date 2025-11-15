
import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

# Load the model
svc_model = joblib.load("svc_model.pkl")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get data from the form
        data = request.form.to_dict()
        
        # Convert data to a pandas DataFrame
        df = pd.DataFrame([data])

        # Ensure correct data types for numeric features
        for col in ['''tenure''', '''MonthlyCharges''', '''TotalCharges''', '''SeniorCitizen''']:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='''coerce''')
        
        df = df.fillna(0) # Simple imputation for this example

        # Make a prediction
        prediction = svc_model.predict(df)[0]
        probability = svc_model.predict_proba(df)[0]
        
        response = {
            "prediction": prediction,
            "probability_churn": f"{probability[1]*100:.2f}%",
            "probability_no_churn": f"{probability[0]*100:.2f}%"
        }

        return jsonify(response)

    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    app.run(debug=True, port=8080)
