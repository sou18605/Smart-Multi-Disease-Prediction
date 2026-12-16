
import pandas as pd
import joblib

# Step 1: Load trained model
model = joblib.load("models/liver_model_tuned.pkl")

print("\n===================================")
print("   LIVER DISEASE PREDICTION SYSTEM")
print("===================================")

# Step 2: Get patient information
age = float(input("Enter Age: "))

gender = input("Enter Gender (Male/Female): ").strip().capitalize()

total_bilirubin = float(input("Enter Total Bilirubin: "))
direct_bilirubin = float(input("Enter Direct Bilirubin: "))

alkaline_phosphotase = float(input("Enter Alkaline Phosphotase: "))

alamine_aminotransferase = float(
    input("Enter Alamine Aminotransferase: ")
)

aspartate_aminotransferase = float(
    input("Enter Aspartate Aminotransferase: ")
)

total_protiens = float(input("Enter Total Proteins: "))

albumin = float(input("Enter Albumin: "))

albumin_globulin_ratio = input(
    "Enter Albumin and Globulin Ratio (leave blank if unknown): "
).strip()

if albumin_globulin_ratio == "":
    albumin_globulin_ratio = float("nan")
else:
    albumin_globulin_ratio = float(albumin_globulin_ratio)

# Step 3: Create input DataFrame
input_data = pd.DataFrame([{
    "Age": age,
    "Gender": gender,
    "Total_Bilirubin": total_bilirubin,
    "Direct_Bilirubin": direct_bilirubin,
    "Alkaline_Phosphotase": alkaline_phosphotase,
    "Alamine_Aminotransferase": alamine_aminotransferase,
    "Aspartate_Aminotransferase": aspartate_aminotransferase,
    "Total_Protiens": total_protiens,
    "Albumin": albumin,
    "Albumin_and_Globulin_Ratio": albumin_globulin_ratio
}])

# Step 4: Predict result
prediction = model.predict(input_data)[0]

# Step 5: Display result
print("\n===================================")
print("           PREDICTION")
print("===================================")

if prediction == 1:
    print("Model prediction: LIVER DISEASE")
else:
    print("Model prediction: NO LIVER DISEASE")

print("\nNote: This is an educational ML prediction")
print("and not a medical diagnosis.")
print("===================================")
