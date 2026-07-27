import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# ==============================
# Load Dataset
# ==============================
df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Remove Customer ID
df.drop("customerID", axis=1, inplace=True)

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

# One-Hot Encoding
df = pd.get_dummies(df, drop_first=True)

# Features & Target
X = df.drop("Churn_Yes", axis=1)
y = df["Churn_Yes"]

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ==============================
# Models
# ==============================
models = {
    "Logistic Regression": LogisticRegression(max_iter=5000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    )
}

best_model = None
best_accuracy = 0
best_name = ""
best_auc = 0

# ==============================
# Train Models
# ==============================
for name, model in models.items():

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    auc = roc_auc_score(
        y_test,
        model.predict_proba(X_test)[:, 1]
    )

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    print(f"Accuracy : {accuracy:.4f}")
    print(f"ROC-AUC  : {auc:.4f}")

    print("\nClassification Report")
    print(classification_report(y_test, predictions))

    print("Confusion Matrix")
    print(confusion_matrix(y_test, predictions))

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model
        best_name = name
        best_auc = auc

# ==============================
# Save Model & Features
# ==============================
joblib.dump(best_model, "model/churn_model.pkl")
joblib.dump(X.columns.tolist(), "model/features.pkl")

# ==============================
# Save Feature Importance
# ==============================
if hasattr(best_model, "feature_importances_"):

    importance = pd.DataFrame({
        "Feature": X.columns,
        "Importance": best_model.feature_importances_
    })

    importance = importance.sort_values(
        by="Importance",
        ascending=False
    ).head(10)

    plt.figure(figsize=(10, 6))
    plt.barh(
        importance["Feature"],
        importance["Importance"]
    )

    plt.gca().invert_yaxis()
    plt.title("Top 10 Important Features")
    plt.xlabel("Importance")
    plt.tight_layout()

    plt.savefig("model/feature_importance.png")
    plt.close()

# ==============================
# Final Summary
# ==============================
print("\n" + "=" * 60)
print("Training Completed Successfully!")
print("=" * 60)
print(f"Best Model      : {best_name}")
print(f"Best Accuracy   : {best_accuracy:.4f}")
print(f"Best ROC-AUC    : {best_auc:.4f}")
print("Model Saved     : model/churn_model.pkl")
print("Features Saved  : model/features.pkl")

if hasattr(best_model, "feature_importances_"):
    print("Feature Plot    : model/feature_importance.png")

print("=" * 60)