"""
Q.17 (B): Develop a Multiple Linear Regression model to predict car prices using
multiple features. Dataset Source: Kaggle - Car Price Prediction Dataset
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "CarPrice_Assignment.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def main():
    df = pd.read_csv(DATA_PATH)

    numeric_features = [
        "wheelbase", "carlength", "carwidth", "carheight",
        "curbweight", "enginesize", "boreratio", "horsepower",
        "citympg", "highwaympg",
    ]
    cat_features = ["fueltype", "aspiration", "carbody", "drivewheel"]

    X = pd.get_dummies(df[numeric_features + cat_features], drop_first=True, dtype=float)
    y = df["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    n, p = X_test.shape
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    print("=== Multiple Linear Regression: Car Price Prediction ===")
    print(f"Training Samples: {len(X_train)}, Test Samples: {len(X_test)}, Features: {p}")
    print(f"Intercept: {model.intercept_:.2f}")
    print("\nTop Feature Coefficients (by magnitude):")
    coef_df = pd.DataFrame({"Feature": X.columns, "Coefficient": model.coef_})
    print(coef_df.reindex(coef_df["Coefficient"].abs().sort_values(ascending=False).index).head(10).to_string(index=False))

    print("\n=== Model Evaluation on Test Set ===")
    print(f"R-squared (R2)     : {r2:.4f}")
    print(f"Adjusted R-squared : {adj_r2:.4f}")
    print(f"MAE                : {mae:.2f}")
    print(f"RMSE               : {rmse:.2f}")

    # Visualization
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].scatter(y_test, y_pred, alpha=0.75, color="royalblue")
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    axes[0].plot(lims, lims, "r--", linewidth=1.5)
    axes[0].set_title(f"Actual vs Predicted Car Price (R2 = {r2:.3f})")
    axes[0].set_xlabel("Actual Price")
    axes[0].set_ylabel("Predicted Price")

    residuals = y_test - y_pred
    axes[1].scatter(y_pred, residuals, alpha=0.75, color="darkorange")
    axes[1].axhline(0, color="black", linestyle="--")
    axes[1].set_title("Residuals vs Predicted Price")
    axes[1].set_xlabel("Predicted Price")
    axes[1].set_ylabel("Residuals")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Q17_B_car_price_mlr.png"), dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
