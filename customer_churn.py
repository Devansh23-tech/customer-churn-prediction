
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

# Create sample customer dataset
data = {
    "Age": [22, 35, 45, 28, 50, 32, 41, 26, 55, 38,
            29, 48, 33, 52, 24, 44, 36, 57, 31, 46],
    "MonthlyCharges": [80, 60, 90, 40, 100, 55, 85, 35, 110, 75,
                       45, 95, 65, 105, 30, 88, 70, 115, 50, 92],
    "Tenure": [2, 24, 36, 3, 48, 12, 30, 1, 60, 18,
               5, 42, 15, 55, 2, 33, 20, 60, 7, 40],
    "Churn": ["Yes", "No", "No", "Yes", "No", "No", "No", "Yes",
              "No", "No", "Yes", "No", "No", "No", "Yes", "No",
              "No", "No", "Yes", "No"]
}

df = pd.DataFrame(data)

# Encode target variable
encoder = LabelEncoder()
df["Churn"] = encoder.fit_transform(df["Churn"])

# Separate features and target
X = df.drop("Churn", axis=1)
y = df["Churn"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Train Random Forest model
model = RandomForestClassifier(
    n_estimators=100, random_state=42
)
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Evaluate model
accuracy = accuracy_score(y_test, predictions)

print("Customer Churn Prediction")
print("Accuracy:", round(accuracy * 100, 2), "%")
print("\nClassification Report:")
print(classification_report(y_test, predictions))

# Predict a new customer
new_customer = pd.DataFrame(
    [[30, 85, 4]],
    columns=["Age", "MonthlyCharges", "Tenure"]
)

result = model.predict(new_customer)

if result[0] == 1:
    print("Prediction: Customer may leave (Churn)")
else:
    print("Prediction: Customer likely to stay")
