"""
Q.12 (B): Develop a Simple Linear Regression model to predict house prices based
on area. Dataset Source: Kaggle - House Price Prediction Dataset
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "Housing.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def main():
    df = pd.read_csv(DATA_PATH)
    X = df[["area"]]
    y = df["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    slope = model.coef_[0]
    intercept = model.intercept_
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    print("=== Simple Linear Regression: House Price vs Area ===")
    print(f"Regression Equation: Price = {intercept:,.2f} + {slope:,.2f} * Area")
    print(f"R-squared (R2)     : {r2:.4f}")
    print(f"MAE                : {mae:,.2f}")
    print(f"RMSE               : {rmse:,.2f}")

    # Sample prediction
    sample_areas = pd.DataFrame({"area": [3000, 5000, 7500]})
    sample_preds = model.predict(sample_areas)
    print("\nSample Price Predictions:")
    for a, p in zip(sample_areas["area"], sample_preds):
        print(f"  Area = {a} sq.ft -> Predicted Price = {p:,.2f}")

    # Visualization
    plt.figure(figsize=(8.5, 5.5))
    plt.scatter(X_test["area"], y_test, color="steelblue", alpha=0.7, label="Actual Test Data")
    x_line = np.linspace(X["area"].min(), X["area"].max(), 100).reshape(-1, 1)
    plt.plot(x_line, model.predict(pd.DataFrame(x_line, columns=["area"])),
             color="crimson", linewidth=2, label="Regression Line")
    plt.title(f"Simple Linear Regression: House Price vs Area (R2 = {r2:.3f})")
    plt.xlabel("Area (sq. ft)")
    plt.ylabel("Price")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Q12_B_house_price_slr.png"), dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
