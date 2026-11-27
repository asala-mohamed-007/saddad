
from flask import Flask, request, jsonify
import joblib
import json

# Create Flask application
app = Flask(__name__)

# Load the saved ML model
model = joblib.load("models/classifier.joblib")

# Load the saved TF-IDF vectorizer
vectorizer = joblib.load("models/vectorizer.joblib")

# Load tips from JSON file
with open("tips.json", "r", encoding="utf-8") as file:
    tips_data = json.load(file)


# Create API endpoint
@app.route("/predict", methods=["POST"])
def predict():

    # Get JSON data sent by the user
    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({
            "error": "Request body must be a JSON object."
        }), 400

    # Get problem description
    description = data.get("description", "")

    # Validate input
    if not isinstance(description, str) or not description.strip():
        return jsonify({
            "error": "Please enter a valid problem description."
        }), 400

    # Convert description to TF-IDF
    text_tfidf = vectorizer.transform([description])

    # Predict category
    prediction = model.predict(text_tfidf)

    predicted_category = prediction[0]

    # Get related tips
    tips = tips_data.get(predicted_category, [])

    # Return result as JSON
    return jsonify({
        "category": predicted_category,
        "tips": tips
    })


# Run Flask server
import os

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000))
    )