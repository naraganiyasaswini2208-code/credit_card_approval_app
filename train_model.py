"""
Credit Card Approval Prediction - Model Training
Trains Logistic Regression, Decision Tree, Random Forest, and XGBoost,
then saves the best model (Random Forest) + scaler + label encoders.
"""

import pandas as pd
import numpy as np
import joblib
import warnings

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("xgboost not installed - skipping XGBoost model (pip install xgboost to enable)")

warnings.filterwarnings("ignore")

# ---------- 1. Load Data ----------
application = pd.read_csv("Dataset/application_record.csv")
credit = pd.read_csv("Dataset/credit_record.csv")

print("Application:", application.shape)
print("Credit:", credit.shape)

# ---------- 2. Merge ----------
df = application.merge(credit, on="ID", how="inner")
print("Merged:", df.shape)

# ---------- 3. Target Creation ----------
# STATUS: X=no loan, C=paid off, 0=past due <30 days -> treat as "good" (0)
# 1,2,3,4,5 = overdue -> treat as "risky" (1)
df["TARGET"] = df["STATUS"].apply(lambda x: 0 if x in ["X", "C", "0"] else 1)
df.drop(columns=["STATUS"], inplace=True)

print(df["TARGET"].value_counts())

# ---------- 4. Missing Values ----------
df["OCCUPATION_TYPE"] = df["OCCUPATION_TYPE"].fillna("Unknown")

# ---------- 5. Encode Categorical Columns ----------
categorical_columns = [
    "CODE_GENDER",
    "FLAG_OWN_CAR",
    "FLAG_OWN_REALTY",
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE",
    "OCCUPATION_TYPE",
]

label_encoders = {}
for col in categorical_columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le

joblib.dump(label_encoders, "models/label_encoders.pkl")

# ---------- 6. Train / Test Split ----------
X = df.drop("TARGET", axis=1)
y = df["TARGET"]

print("Feature columns:", list(X.columns))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------- 7. Scale ----------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

joblib.dump(scaler, "models/scaler.pkl")

# ---------- 8. Train Models ----------
def evaluate(name, model, X_te, y_te):
    preds = model.predict(X_te)
    acc = accuracy_score(y_te, preds)
    print(f"\n{name} Accuracy: {acc:.4f}")
    print(classification_report(y_te, preds))
    return acc

lr = LogisticRegression(class_weight="balanced", random_state=42, max_iter=1000)
lr.fit(X_train_scaled, y_train)
acc_lr = evaluate("Logistic Regression", lr, X_test_scaled, y_test)

dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train_scaled, y_train)
acc_dt = evaluate("Decision Tree", dt, X_test_scaled, y_test)

rf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")
rf.fit(X_train_scaled, y_train)
acc_rf = evaluate("Random Forest", rf, X_test_scaled, y_test)

if XGBOOST_AVAILABLE:
    xgb = XGBClassifier(random_state=42, eval_metric="logloss")
    xgb.fit(X_train_scaled, y_train)
    acc_xgb = evaluate("XGBoost", xgb, X_test_scaled, y_test)
else:
    acc_xgb = None

# ---------- 9. Save Best Model (Random Forest, matches app.py) ----------
joblib.dump(rf, "models/credit_card_model.pkl")

print("\n=== Summary ===")
print(f"Logistic Regression: {acc_lr:.4f}")
print(f"Decision Tree:       {acc_dt:.4f}")
print(f"Random Forest:       {acc_rf:.4f}")
print(f"XGBoost:              {acc_xgb:.4f}" if acc_xgb is not None else "XGBoost:              (not installed)")
print("\nModel, scaler, and encoders saved to models/")
