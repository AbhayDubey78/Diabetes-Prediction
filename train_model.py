import os
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import joblib

def main():
    print("--- Starting Data Cleaning & Model Training Pipeline ---")
    
    # 1. Load the dataset
    dataset_path = "Diabetes_Prediction_Dataset.csv"
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset not found at {dataset_path}")
        return
        
    df = pd.read_csv(dataset_path)
    print(f"Initial dataset shape: {df.shape}")
    
    # 2. Check shape, info(), and describe() statistics
    print("\nInitial columns and data types:")
    print(df.dtypes)
    
    # Drop Patient_ID since it is just an identifier and has no predictive value
    if 'Patient_ID' in df.columns:
        df = df.drop(columns=['Patient_ID'])
        
    # 3. Check for duplicates and drop them
    duplicate_count = df.duplicated().sum()
    print(f"\nNumber of duplicate rows: {duplicate_count}")
    if duplicate_count > 0:
        df = df.drop_duplicates()
        print(f"Shape after dropping duplicates: {df.shape}")
        
    # 4. Handle unrealistic values (e.g., Blood_Pressure = 999)
    # We replace 999 with NaN so it can be handled by imputation
    bp_anomalies = (df['Blood_Pressure'] == 999).sum()
    print(f"Number of Blood_Pressure anomalies (999): {bp_anomalies}")
    df['Blood_Pressure'] = df['Blood_Pressure'].replace(999, np.nan)
    
    # Let's inspect missing values before imputation
    print("\nMissing values count before imputation:")
    print(df.isnull().sum())
    
    # 5. Handle missing values (impute with median)
    # Numerical features to impute: BMI, Glucose, Blood_Pressure
    bmi_median = df['BMI'].median()
    glucose_median = df['Glucose'].median()
    bp_median = df['Blood_Pressure'].median()
    
    df['BMI'] = df['BMI'].fillna(bmi_median)
    df['Glucose'] = df['Glucose'].fillna(glucose_median)
    df['Blood_Pressure'] = df['Blood_Pressure'].fillna(bp_median)
    
    print("\nMissing values count after imputation:")
    print(df.isnull().sum())
    
    # 6. Detect invalid categories (e.g., Gender='Unknown') and correct/remove
    gender_unknowns = (df['Gender'] == 'Unknown').sum()
    print(f"Number of rows with Gender='Unknown': {gender_unknowns}")
    df = df[df['Gender'] != 'Unknown']
    print(f"Shape after removing Gender='Unknown': {df.shape}")
    
    # 7. Encode categorical columns
    print("\nEncoding categorical columns...")
    
    # Check unique values in categorical columns to ensure mapping is correct
    print("Unique Genders:", df['Gender'].unique())
    print("Unique Smoking_Status:", df['Smoking_Status'].unique())
    print("Unique Physical_Activity:", df['Physical_Activity'].unique())
    print("Unique Family_History:", df['Family_History'].unique())
    print("Unique Diabetes (Target):", df['Diabetes'].unique())
    
    # Mappings
    gender_map = {'Male': 1, 'Female': 0}
    family_history_map = {'Yes': 1, 'No': 0}
    diabetes_map = {'Yes': 1, 'No': 0}
    activity_map = {'Low': 0, 'Moderate': 1, 'High': 2}
    smoking_map = {'Never': 0, 'Former': 1, 'Current': 2}
    
    df['Gender'] = df['Gender'].map(gender_map)
    df['Family_History'] = df['Family_History'].map(family_history_map)
    df['Diabetes'] = df['Diabetes'].map(diabetes_map)
    df['Physical_Activity'] = df['Physical_Activity'].map(activity_map)
    df['Smoking_Status'] = df['Smoking_Status'].map(smoking_map)
    
    # Ensure no NaN values were introduced by mapping
    print("\nChecking for any NaNs introduced by mapping:")
    print(df.isnull().sum())
    
    # If any NaNs remain in categorical maps, drop or fill them
    df = df.dropna()
    print(f"Final shape of cleaned dataset for training: {df.shape}")
    
    # Save cleaned dataset stats for frontend display
    summary_stats = {
        "total_records": int(len(df)),
        "diabetic_count": int((df['Diabetes'] == 1).sum()),
        "non_diabetic_count": int((df['Diabetes'] == 0).sum()),
        "average_age": float(df['Age'].mean()),
        "average_bmi": float(df['BMI'].mean()),
        "average_glucose": float(df['Glucose'].mean()),
        "average_bp": float(df['Blood_Pressure'].mean()),
        "average_cholesterol": float(df['Cholesterol'].mean()),
        "average_insulin": float(df['Insulin'].mean()),
        "average_hba1c": float(df['HbA1c'].mean())
    }
    
    with open("dataset_summary.json", "w") as f:
        json.dump(summary_stats, f, indent=4)
    print("Saved dataset_summary.json")

    # 8. Split Features (X) and Target (y)
    feature_cols = [
        'Age', 'Gender', 'BMI', 'Glucose', 'Blood_Pressure', 
        'Cholesterol', 'Insulin', 'HbA1c', 'Smoking_Status', 
        'Physical_Activity', 'Family_History'
    ]
    X = df[feature_cols]
    y = df['Diabetes']
    
    # 9. Train-Test Split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"Training set size: {X_train.shape}")
    print(f"Testing set size: {X_test.shape}")
    
    # 10. Train DecisionTreeClassifier
    # We set a max_depth to prevent overfitting and make it more interpretable
    model = DecisionTreeClassifier(max_depth=5, min_samples_split=10, random_state=42)
    model.fit(X_train, y_train)
    print("DecisionTreeClassifier trained successfully!")
    
    # 11. Evaluate Model
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    
    print("\n--- Model Evaluation ---")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print("Confusion Matrix:")
    print(cm)
    
    # Get feature importances
    importances = model.feature_importances_
    feature_importances = []
    for col, imp in zip(feature_cols, importances):
        feature_importances.append({
            "feature": col,
            "importance": float(imp)
        })
    feature_importances = sorted(feature_importances, key=lambda x: x['importance'], reverse=True)
    
    # Save model metrics
    metrics = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "confusion_matrix": {
            "tn": int(cm[0][0]),
            "fp": int(cm[0][1]),
            "fn": int(cm[1][0]),
            "tp": int(cm[1][1])
        },
        "feature_importances": feature_importances
    }
    
    with open("model_metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)
    print("Saved model_metrics.json")
    
    # 12. Serialize and save the trained model
    model_filename = "diabetes_model.pkl"
    # We save both the model and the expected feature columns to verify prediction input order later
    model_data = {
        "model": model,
        "features": feature_cols,
        "mappings": {
            "gender": gender_map,
            "family_history": family_history_map,
            "physical_activity": activity_map,
            "smoking_status": smoking_map
        }
    }
    joblib.dump(model_data, model_filename)
    print(f"Saved trained model data to {model_filename}")
    print("\n--- Pipeline Completed Successfully ---")

if __name__ == "__main__":
    main()
