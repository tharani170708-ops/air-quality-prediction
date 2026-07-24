from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load model and preprocessor
model = joblib.load("air_quality_model.pkl")
preprocessor = joblib.load("preprocessor.pkl")

@app.route("/")
def home():
    return render_template("home.html")

@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        username = request.form["username"]
        password = request.form["password"]

        if username == "admin" and password == "1234":
            return render_template("index.html")

        else:
            return render_template("login.html", error="Invalid Username or Password")

    return render_template("login.html")



@app.route("/predict", methods=["POST"])
def predict():

    location = request.form["location"]
    date = request.form["date"]
    pm25 = float(request.form["pm25"])
    pm10 = float(request.form["pm10"])
    temperature = float(request.form["temperature"])

    # Convert date
    date = pd.to_datetime(date)

    year = date.year
    month = date.month
    day = date.day
    day_of_week = date.dayofweek

    data = pd.DataFrame({
        "location": [location],
        "pm2.5": [pm25],
        "pm10": [pm10],
        "temperature": [temperature],
        "year": [year],
        "month": [month],
        "day": [day],
        "day_of_week": [day_of_week]
    })

    data = preprocessor.transform(data)

    prediction = model.predict(data)[0]

    return render_template(
        "result.html",
        prediction=round(prediction, 2)
    )


if __name__ == "__main__":
    app.run(debug=True)