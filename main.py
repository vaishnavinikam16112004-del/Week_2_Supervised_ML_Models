import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_diabetes, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    ConfusionMatrixDisplay
)

os.makedirs("output", exist_ok=True)


def regression():
    print("\\n=== REGRESSION: DIABETES DATASET ===")
    data = load_diabetes()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=4, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsRegressor(n_neighbors=5))
        ])
    }

    rows = []
    predictions = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        predictions[name] = pred
        mse = mean_squared_error(y_test, pred)
        rows.append({
            "Model": name,
            "MAE": mean_absolute_error(y_test, pred),
            "MSE": mse,
            "RMSE": mse ** 0.5,
            "R2 Score": r2_score(y_test, pred)
        })

    results = pd.DataFrame(rows).sort_values("R2 Score", ascending=False)
    print(results.round(3).to_string(index=False))
    results.to_csv("output/regression_results.csv", index=False)

    results.set_index("Model")["R2 Score"].plot(
        kind="bar", title="Regression Model Comparison - R2 Score"
    )
    plt.ylabel("R2 Score")
    plt.tight_layout()
    plt.savefig("output/regression_comparison.png")
    plt.close()

    best = results.iloc[0]["Model"]
    print(f"Example prediction ({best}): predicted={predictions[best][0]:.2f}, "
          f"actual={y_test.iloc[0]:.2f}")


def classification():
    print("\\n=== CLASSIFICATION: BREAST CANCER DATASET ===")
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=5000))
        ]),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(n_neighbors=5))
        ])
    }

    rows = []
    predictions = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        predictions[name] = pred
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1 Score": f1_score(y_test, pred, zero_division=0)
        })

    results = pd.DataFrame(rows).sort_values("F1 Score", ascending=False)
    print(results.round(3).to_string(index=False))
    results.to_csv("output/classification_results.csv", index=False)

    results.set_index("Model")[["Accuracy", "Precision", "Recall", "F1 Score"]].plot(
        kind="bar", title="Classification Model Comparison"
    )
    plt.ylabel("Score")
    plt.ylim(0, 1.05)
    plt.tight_layout()
    plt.savefig("output/classification_comparison.png")
    plt.close()

    best = results.iloc[0]["Model"]
    display = ConfusionMatrixDisplay.from_predictions(
        y_test, predictions[best], display_labels=data.target_names
    )
    display.ax_.set_title(f"Confusion Matrix - {best}")
    plt.tight_layout()
    plt.savefig("output/classification_confusion_matrix.png")
    plt.close()
    print("Best model by F1 Score:", best)


if __name__ == "__main__":
    print("WEEK 2 - SUPERVISED MACHINE LEARNING | COGNIFYZ")
    regression()
    classification()
    print("\\nTask completed. Check the output folder for CSV tables and graphs.")
