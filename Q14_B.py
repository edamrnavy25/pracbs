"""
Q.14 (B): Forecast future values using Exponential Smoothing.
Dataset Source: Kaggle - Monthly Sales Dataset
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import SimpleExpSmoothing, Holt, ExponentialSmoothing
from sklearn.metrics import mean_absolute_error, mean_squared_error

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "monthly_sales.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def main():
    df = pd.read_csv(DATA_PATH)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.set_index("Date").asfreq("MS")
    ts = df["Sales"]

    train = ts.iloc[:-12]
    test = ts.iloc[-12:]

    # 1. Simple Exponential Smoothing (SES)
    ses = SimpleExpSmoothing(train, initialization_method="estimated").fit()
    ses_pred = ses.forecast(len(test))

    # 2. Holt's Linear Trend Method
    holt = Holt(train, initialization_method="estimated").fit()
    holt_pred = holt.forecast(len(test))

    # 3. Holt-Winters Seasonal Exponential Smoothing
    hw = ExponentialSmoothing(
        train, trend="add", seasonal="add", seasonal_periods=12, initialization_method="estimated"
    ).fit()
    hw_pred = hw.forecast(len(test))

    print("=== Exponential Smoothing Evaluation (12-Month Holdout) ===")
    for name, pred in [("Simple Exp Smoothing", ses_pred), ("Holt Linear Trend", holt_pred), ("Holt-Winters Seasonal", hw_pred)]:
        mae = mean_absolute_error(test, pred)
        rmse = np.sqrt(mean_squared_error(test, pred))
        print(f"  {name:24s} -> MAE = {mae:6.2f}, RMSE = {rmse:6.2f}")

    # Refit Holt-Winters on full data and forecast next 6 months
    hw_full = ExponentialSmoothing(
        ts, trend="add", seasonal="add", seasonal_periods=12, initialization_method="estimated"
    ).fit()
    future_6 = hw_full.forecast(6)
    print("\n=== Future 6-Month Sales Forecast (Holt-Winters) ===")
    for dt, val in future_6.items():
        print(f"  {dt.strftime('%Y-%m')}: {val:.2f}")

    # Visualization
    plt.figure(figsize=(11, 5.5))
    plt.plot(train.index, train, label="Train", color="steelblue")
    plt.plot(test.index, test, label="Actual Test", color="black", lw=2)
    plt.plot(test.index, ses_pred, "--", label="SES Forecast")
    plt.plot(test.index, holt_pred, "--", label="Holt Trend Forecast")
    plt.plot(test.index, hw_pred, "-", lw=2, color="crimson", label="Holt-Winters Forecast")
    plt.plot(future_6.index, future_6, "o--", color="green", label="Next 6 Months Forecast")
    plt.title("Monthly Sales Forecasting Using Exponential Smoothing")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Q14_B_exponential_smoothing.png"), dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
