
import pandas as pd
import joblib

# Step 1: Load the trained model
model = joblib.load("models/heart_model.pkl")

print("\n===================================")
print("     HEART DISEASE PREDICTION")
print("===================================")

# Step 2: Accept patient information
age = float(input("Enter Age: "))
sex = int(input("Enter Sex (0 = Female, 1 = Male): "))
cp = int(input("Enter Chest Pain Type (0-3): "))
trestbps = float(input("Enter Resting Blood Pressure: "))
chol = float(input("Enter Cholesterol Level: "))
fbs = int(input("Enter Fasting Blood Sugar (0 = No, 1 = Yes): "))
restecg = int(input("Enter Resting ECG Result (0-2): "))
thalach = float(input("Enter Maximum Heart Rate: "))
exang = int(input("Enter Exercise Induced Angina (0 = No, 1 = Yes): "))
oldpeak = float(input("Enter ST Depression: "))
slope = int(input("Enter Slope (0-2): "))
ca = int(input("Enter Number of Major Vessels (0-4): "))
thal = int(input("Enter Thalassemia Value: "))

# Step 3: Create input DataFrame
input_data = pd.DataFrame([{
    "age": age,
    "sex": sex,
    "cp": cp,
    "trestbps": trestbps,
    "chol": chol,
    "fbs": fbs,
    "restecg": restecg,
    "thalach": thalach,
    "exang": exang,
    "oldpeak": oldpeak,
    "slope": slope,
    "ca": ca,
    "thal": thal
}])

# Step 4: Make prediction
prediction = model.predict(input_data)

# Step 5: Display result
print("\n===================================")
print("          PREDICTION RESULT")
print("===================================")

if prediction[0] == 1:
    print("The model predicts: HEART DISEASE DETECTED")
else:
    print("The model predicts: NO HEART DISEASE DETECTED")

print("\nNote: This is an educational prediction")
print("and is not a medical diagnosis.")
print("===================================")
