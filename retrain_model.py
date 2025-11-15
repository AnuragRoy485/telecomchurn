
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
from sklearn.calibration import CalibratedClassifierCV
import joblib

# Load the dataset
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Data preprocessing
df = df.copy()
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.dropna(subset=["TotalCharges"])
df = df.drop("customerID", axis=1)

# Separate features and target
X = df.drop("Churn", axis=1)
y = df["Churn"]

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Define numerical and categorical features
numerical = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical = X.select_dtypes(include=['object']).columns.tolist()

# Create a preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)
    ]
)

# Create the model pipeline
model = Pipeline([
    ("preprocess", preprocessor),
    ("svc", SVC(kernel='rbf', probability=True, class_weight='balanced'))
])

# Define the parameter grid
param_grid = {
    "svc__C": [0.1, 1, 5, 10, 20],
    "svc__gamma": ["scale", "auto", 1, 0.1, 0.01, 0.001],
    "svc__kernel": ["rbf"]
}

# Perform Grid Search
grid = GridSearchCV(model, param_grid, cv=3, scoring='accuracy', n_jobs=-1)
grid.fit(X_train, y_train)

# Get the best model
best_model = grid.best_estimator_

# Calibrate the model
svc_model = CalibratedClassifierCV(best_model, cv=3)
svc_model.fit(X_train, y_train)

# Save the retrained model
joblib.dump(svc_model, "svc_model.pkl")

print("Model retrained and saved as svc_model.pkl")
