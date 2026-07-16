import os
import json
import pandas as pd
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib

app = Flask(__name__, static_folder='static', static_url_path='')
CORS(app)

MODEL_FILE = "diabetes_model.pkl"
METRICS_FILE = "model_metrics.json"
SUMMARY_FILE = "dataset_summary.json"

# Load the trained model and associated metadata
model_data = None
if os.path.exists(MODEL_FILE):
    try:
        model_data = joblib.load(MODEL_FILE)
        print("Trained model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
else:
    print(f"Warning: Model file {MODEL_FILE} not found. Please run train_model.py first.")

@app.route('/')
def index():
    """Serves the main landing page of the dashboard."""
    return app.send_static_file('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Accepts patient data and returns the diabetes prediction along with confidence levels."""
    if model_data is None:
        return jsonify({
            "success": False, 
            "error": "Model is not loaded. Please ensure train_model.py has been run."
        }), 500
        
    try:
        data = request.json
        if not data:
            return jsonify({"success": False, "error": "No input data provided"}), 400
            
        # Extract features and map/format them
        # Expected features: ['Age', 'Gender', 'BMI', 'Glucose', 'Blood_Pressure', 'Cholesterol', 'Insulin', 'HbA1c', 'Smoking_Status', 'Physical_Activity', 'Family_History']
        
        # Mappings matching training data
        gender_map = model_data["mappings"]["gender"]
        family_history_map = model_data["mappings"]["family_history"]
        activity_map = model_data["mappings"]["physical_activity"]
        smoking_map = model_data["mappings"]["smoking_status"]
        
        # Parse inputs
        raw_gender = data.get("Gender", "").strip()
        raw_family_history = data.get("Family_History", "").strip()
        raw_activity = data.get("Physical_Activity", "").strip()
        raw_smoking = data.get("Smoking_Status", "").strip()
        
        # Input validation and mapping
        if raw_gender not in gender_map:
            return jsonify({"success": False, "error": f"Invalid Gender: {raw_gender}"}), 400
        if raw_family_history not in family_history_map:
            return jsonify({"success": False, "error": f"Invalid Family History: {raw_family_history}"}), 400
        if raw_activity not in activity_map:
            return jsonify({"success": False, "error": f"Invalid Physical Activity: {raw_activity}"}), 400
        if raw_smoking not in smoking_map:
            return jsonify({"success": False, "error": f"Invalid Smoking Status: {raw_smoking}"}), 400
            
        gender_encoded = gender_map[raw_gender]
        family_history_encoded = family_history_map[raw_family_history]
        activity_encoded = activity_map[raw_activity]
        smoking_encoded = smoking_map[raw_smoking]
        
        # Parse numerical values with robust error handling
        try:
            age = float(data.get("Age"))
            bmi = float(data.get("BMI"))
            glucose = float(data.get("Glucose"))
            bp = float(data.get("Blood_Pressure"))
            cholesterol = float(data.get("Cholesterol"))
            insulin = float(data.get("Insulin"))
            hba1c = float(data.get("HbA1c"))
        except (ValueError, TypeError) as e:
            return jsonify({"success": False, "error": f"Invalid numerical value: {str(e)}"}), 400
            
        # Create dictionary in the exact feature order
        input_dict = {
            'Age': age,
            'Gender': gender_encoded,
            'BMI': bmi,
            'Glucose': glucose,
            'Blood_Pressure': bp,
            'Cholesterol': cholesterol,
            'Insulin': insulin,
            'HbA1c': hba1c,
            'Smoking_Status': smoking_encoded,
            'Physical_Activity': activity_encoded,
            'Family_History': family_history_encoded
        }
        
        # Convert to pandas DataFrame with correct columns
        features_df = pd.DataFrame([input_dict], columns=model_data["features"])
        
        # Run prediction
        model = model_data["model"]
        prediction = int(model.predict(features_df)[0])
        probabilities = model.predict_proba(features_df)[0]
        
        # Compute confidence score
        confidence = float(probabilities[prediction])
        
        # Risk assessment feedback logic
        risk_level = "High Risk" if prediction == 1 else "Low Risk"
        
        recommendations = []
        if prediction == 1:
            recommendations.append("We highly recommend scheduling an appointment with a healthcare professional for a formal clinical evaluation.")
            if glucose > 140 or hba1c > 6.5:
                recommendations.append("Your blood sugar metrics (Glucose and/or HbA1c) are elevated. Consider monitoring your daily intake of refined carbohydrates and sugars.")
            if bmi > 25:
                recommendations.append("Managing body weight through balanced nutrition and consulting a dietitian can significantly help control metabolic risks.")
            if activity_encoded == 0:
                recommendations.append("Try to introduce light exercise, such as walking for 30 minutes daily, to improve insulin sensitivity.")
        else:
            recommendations.append("Keep maintaining your healthy lifestyle habits!")
            if bmi > 25:
                recommendations.append("Your overall risk is low, but your BMI is slightly elevated. Consider a balanced fitness and nutrition plan to maintain wellness.")
            if raw_smoking == "Current":
                recommendations.append("Smoking increases long-term cardiovascular risks associated with metabolism. Quitting smoking can significantly boost your overall health profile.")
            if activity_encoded < 2:
                recommendations.append("Increasing regular cardiovascular physical activity can help keep your blood pressure and blood sugar in optimal ranges.")
                
        return jsonify({
            "success": True,
            "prediction": prediction,
            "risk_level": risk_level,
            "confidence": confidence,
            "probability_diabetic": float(probabilities[1]),
            "probability_non_diabetic": float(probabilities[0]),
            "recommendations": recommendations
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"success": False, "error": f"An internal server error occurred: {str(e)}"}), 500

@app.route('/metrics', methods=['GET'])
def get_metrics():
    """Serves the model evaluation metrics."""
    if not os.path.exists(METRICS_FILE):
        return jsonify({"success": False, "error": "Metrics file not found. Please train model."}), 404
        
    try:
        with open(METRICS_FILE, "r") as f:
            metrics_data = json.load(f)
        return jsonify({"success": True, "metrics": metrics_data})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/data-summary', methods=['GET'])
def get_summary():
    """Serves summary statistics of the dataset."""
    if not os.path.exists(SUMMARY_FILE):
        return jsonify({"success": False, "error": "Summary statistics file not found. Please train model."}), 404
        
    try:
        with open(SUMMARY_FILE, "r") as f:
            summary_data = json.load(f)
        return jsonify({"success": True, "summary": summary_data})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

if __name__ == '__main__':
    # Ensure static directory exists
    os.makedirs('static', exist_ok=True)
    print("Starting Flask server on http://localhost:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)
