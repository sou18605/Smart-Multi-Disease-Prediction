
import pandas as pd
import joblib

# Step 1: Load the trained model
model = joblib.load("models/diabetes_model.pkl")

# Step 2: Load feature names
features = joblib.load("models/diabetes_features.pkl")

print("\n======================================")
print("       DIABETES PREDICTION SYSTEM")
print("======================================")

# Step 3: Take patient information
print("\nENTER THE FOLLOWING DETAILS")

pregnancies = float(input("Number of Pregnancies: "))
glucose = float(input("Glucose Level: "))
blood_pressure = float(input("Blood Pressure: "))
skin_thickness = float(input("Skin Thickness: "))
insulin = float(input("Insulin Level: "))
bmi = float(input("BMI: "))
diabetes_pedigree = float(input("Diabetes Pedigree Function: "))
age = float(input("Age: "))

# Step 4: Store input values
patient_data = {
    "Pregnancies": pregnancies,
    "Glucose": glucose,
    "BloodPressure": blood_pressure,
    "SkinThickness": skin_thickness,
    "Insulin": insulin,
    "BMI": bmi,
    "DiabetesPedigreeFunction": diabetes_pedigree,
    "Age": age
}

# Step 5: Convert input into DataFrame
input_df = pd.DataFrame([patient_data])

# Step 6: Arrange columns in the correct order
input_df = input_df[features]

# Step 7: Replace invalid zero measurements
zero_columns = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

for column in zero_columns:
    input_df[column] = input_df[column].replace(0, float("nan"))

# Step 8: Predict diagnosis class
prediction = model.predict(input_df)[0]

# Step 9: Display prediction
print("\n======================================")
print("           PREDICTION RESULT")
print("======================================")

if prediction == 1:
    print("Model Prediction: Positive class (1)")
else:
    print("Model Prediction: Negative class (0)")

print("\nNote: This is an educational machine learning")
print("prediction, not a medical diagnosis.")
print("Please consult a qualified healthcare professional.")
