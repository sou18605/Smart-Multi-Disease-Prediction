
import pandas as pd
import numpy as np
import joblib

from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Step 1: Load the original dataset
df = pd.read_csv("datasets/diabetes.csv")

# Step 2: Clean column names
df.columns = df.columns.str.strip()

# Step 3: Separate input features and target variable
X = df.drop("Diagnosis", axis=1)
y = df["Diagnosis"]

# Step 4: Replace invalid zero values with NaN
zero_columns = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

for column in zero_columns:
    X[column] = X[column].replace(0, np.nan)

# Step 5: Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Step 6: Handle missing values
imputer = SimpleImputer(strategy="median")

X_train = pd.DataFrame(
    imputer.fit_transform(X_train),
    columns=X.columns
)

X_test = pd.DataFrame(
    imputer.transform(X_test),
    columns=X.columns
)

# Step 7: Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Step 8: Train the model
model.fit(X_train, y_train)

print("\nMODEL TRAINING COMPLETED SUCCESSFULLY")

# Step 9: Make predictions
y_pred = model.predict(X_test)

# Step 10: Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL ACCURACY")
print(f"{accuracy * 100:.2f}%")

# Step 11: Display classification report
print("\nCLASSIFICATION REPORT")
print(classification_report(y_test, y_pred))

# Step 12: Display confusion matrix
print("\nCONFUSION MATRIX")
print(confusion_matrix(y_test, y_pred))

# Step 13: Save the trained model and imputer
joblib.dump(model, "models/diabetes_model.pkl")
joblib.dump(imputer, "models/diabetes_imputer.pkl")

# Step 14: Save feature column names
joblib.dump(X.columns.tolist(), "models/diabetes_features.pkl")

print("\nMODEL AND PREPROCESSING OBJECTS SAVED SUCCESSFULLY")
