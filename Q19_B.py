"""
Q.19 (B): Measure trend using the Least Squares Method.
Dataset Source: Kaggle - Retail Sales Dataset
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "retail_sales.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def main():
    df = pd.read_csv(DATA_PATH)
    n = len(df)
    years = df["Year"].values
    y = df["Sales"].values

    # Coded time X = Year - mean(Year), so sum(X) = 0
    t_mean = years.mean()
    X = years - t_mean

    # Least Squares Normal Equations when sum(X) = 0:
    # a = sum(Y) / n,  b = sum(X * Y) / sum(X^2)
    a = y.sum() / n
    b = (X * y).sum() / (X ** 2).sum()
    y_trend = a + b * X

    table = pd.DataFrame({
        "Year": years,
        "Sales (Y)": y,
        "X (t - mean)": X,
        "X^2": X ** 2,
        "X * Y": X * y,
        "Trend (Yc)": y_trend,
    })

    print("=== Least Squares Trend Analysis (Retail Sales) ===")
    print(table.round(2).to_string(index=False))
    print(f"\nTrend Equation (with origin at {t_mean:.1f}): Yc = {a:.4f} + ({b:.4f}) * X")
    print(f"Annual Trend Slope (b): +{b:.4f} sales units per year")

    # Forecast next 3 years
    future_years = np.array([years.max() + 1, years.max() + 2, years.max() + 3])
    future_X = future_years - t_mean
    future_sales = a + b * future_X
    print("\n=== Trend Forecasts for Next 3 Years ===")
    for yr, val in zip(future_years, future_sales):
        print(f"  Year {yr}: Forecast Sales = {val:.2f}")

    # Visualization
    plt.figure(figsize=(9, 5))
    plt.plot(years, y, "o-", label="Actual Sales", color="steelblue")
    plt.plot(years, y_trend, "--", label="Least Squares Trend Line", color="crimson", linewidth=2)
    plt.plot(future_years, future_sales, "s--", label="3-Year Forecast", color="green")
    plt.title("Retail Sales Trend Using Least Squares Method")
    plt.xlabel("Year")
    plt.ylabel("Sales")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Q19_B_least_squares_trend.png"), dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
