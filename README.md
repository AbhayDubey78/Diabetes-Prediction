# Diabetes Prediction System

An interactive machine learning application that predicts the likelihood of diabetes based on patient diagnostic features. It features a data cleaning pipeline, a Decision Tree classifier, and a beautiful, glassmorphic dashboard built using Flask, HTML5, CSS3, and JavaScript.

## Project Structure

```text
Diabetes_Prediction/
│
├── static/
│   ├── index.html                  # Dashboard HTML Structure
│   ├── styles.css                  # Modern Glassmorphism Styling
│   └── app.js                      # API Calls & Interactive Dashboard
│
├── app.py                          # Flask API Server
├── train_model.py                  # ML Data Cleaning & Model Training
├── Diabetes_Prediction_Dataset.csv # Raw Dataset
├── Diabetes_Data_Cleaning_Guide.txt# Reference Data Cleaning Guide
├── requirements.txt                # Python Dependencies
├── .gitignore                      # Git Ignore Rules
└── README.md                       # Documentation
```

## Features

- **Diagnostic Predictor**: Enter patient metrics (Glucose, HbA1c, Age, BMI, BP, etc.) to receive an instant risk assessment (Low Risk vs. High Risk) with a prediction confidence percentage.
- **Model Performance Dashboard**: View real-time model evaluation metrics (Accuracy, Precision, Recall, F1-score) and interactive visualizations of the Confusion Matrix and Feature Importances.
- **Data Insights**: View general distributions of key dataset metrics like average BMI, blood pressure, glucose levels, and target class balance.

## Data Cleaning Pipeline

The raw dataset contains several missing values and anomalies, which are resolved in `train_model.py` according to the cleaning guide:
1. **Duplicates**: Removes duplicate rows to prevent training bias.
2. **Missing Values**:
   - `BMI` and `Glucose` missing values are imputed using their respective median values.
3. **Invalid Categories**:
   - Rows with `Gender = 'Unknown'` are removed to ensure diagnostic consistency.
4. **Anomalous Values**:
   - Unrealistic `Blood_Pressure` values of `999` are replaced with the dataset's median blood pressure.
5. **Feature Encoding**:
   - `Gender`: Female (0), Male (1).
   - `Family_History`: No (0), Yes (1).
   - `Physical_Activity`: Low (0), Moderate (1), High (2).
   - `Smoking_Status`: Never (0), Former (1), Current (2).
   - `Diabetes` (Target): No (0), Yes (1).

## Model

The machine learning model is a **Decision Tree Classifier** trained using `scikit-learn` on an 80/20 train-test split of the cleaned dataset.

## Setup Instructions

### 1. Install Dependencies

Install the required python packages using pip:
```bash
pip install -r requirements.txt
```

### 2. Train the Model

Before running the Flask app, run the training script to clean the data, train the classifier, and export the trained model (`diabetes_model.pkl`) and metrics (`model_metrics.json`):
```bash
python train_model.py
```

### 3. Run the Flask Web Application

Start the Flask development server:
```bash
python app.py
```

Once running, navigate to `http://localhost:5000` in your web browser.
