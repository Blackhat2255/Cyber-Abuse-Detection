from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load the trained model
model = joblib.load("Model/cyber_abuse_model.pkl")
vectorizer = joblib.load("Model/tfidf_vectorizer.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    comment = request.form["comment"]

    comment_vector = vectorizer.transform([comment])

    prediction = model.predict(comment_vector)

    if prediction[0] == 1:
        result = "Non-Abusive 😊"
    else:
        result = "Abusive 🚨"

    return render_template("index.html", prediction=result)


if __name__ == "__main__":
    app.run(debug=True)