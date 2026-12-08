"""
Q.18 (B): Apply appropriate regression techniques to solve a real-world business
problem using a suitable dataset (Advertising Spend -> Sales Prediction).
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "Advertising.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def evaluate(name: str, model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    return {
        "Model": name,
        "R2": r2_score(y_test, preds),
        "MAE": mean_absolute_error(y_test, preds),
        "RMSE": np.sqrt(mean_squared_error(y_test, preds)),
    }, preds


def main():
    df = pd.read_csv(DATA_PATH)
    features = ["TV", "Radio", "Newspaper"]
    X = df[features]
    y = df["Sales"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Multiple Linear Regression": LinearRegression(),
        "Ridge Regression (alpha=1.0)": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Lasso Regression (alpha=0.1)": make_pipeline(StandardScaler(), Lasso(alpha=0.1)),
        "Polynomial Regression (deg=2)": make_pipeline(PolynomialFeatures(degree=2), LinearRegression()),
    }

    results = []
    pred_map = {}
    for name, mdl in models.items():
        metrics, preds = evaluate(name, mdl, X_train, X_test, y_train, y_test)
        results.append(metrics)
        pred_map[name] = preds

    results_df = pd.DataFrame(results).sort_values("R2", ascending=False)
    print("=== Business Problem: Predicting Sales from Ad Budgets ===")
    print(results_df.round(4).to_string(index=False))

    mlr = models["Multiple Linear Regression"]
    print("\n=== Linear Regression Business Interpretation ===")
    print(f"Intercept (Base Sales): {mlr.intercept_:.4f}")
    for feat, coef in zip(features, mlr.coef_):
        print(f"  {feat:10s}: +{coef:.4f} sales units per $1k ad spend")

    best_name = results_df.iloc[0]["Model"]
    best_preds = pred_map[best_name]
    print(f"\nBest Performing Technique: {best_name}")

    # Visualization
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].barh(results_df["Model"], results_df["R2"], color="teal")
    axes[0].set_xlim(0.8, 1.02)
    axes[0].set_title("Model Comparison (R2 Score)")
    axes[0].set_xlabel("R2 Score")

    axes[1].scatter(y_test, best_preds, color="navy", alpha=0.75)
    lims = [min(y_test.min(), best_preds.min()), max(y_test.max(), best_preds.max())]
    axes[1].plot(lims, lims, "r--")
    axes[1].set_title(f"Actual vs Predicted Sales ({best_name})")
    axes[1].set_xlabel("Actual Sales")
    axes[1].set_ylabel("Predicted Sales")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Q18_B_business_regression.png"), dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
