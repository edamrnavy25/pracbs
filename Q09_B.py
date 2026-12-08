"""
Q.9 (B): Analyze the components of a time series.
Dataset Source: Kaggle - Air Passengers Dataset
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "AirPassengers.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def main():
    df = pd.read_csv(DATA_PATH)
    df["Month"] = pd.to_datetime(df["Month"])
    df = df.set_index("Month").asfreq("MS")
    ts = df["Passengers"]

    print("=== Air Passengers Time Series Summary ===")
    print(f"Observations: {len(ts)} ({ts.index.min().date()} to {ts.index.max().date()})")
    print(ts.describe().round(2))

    # Augmented Dickey-Fuller Stationarity Test
    adf_res = adfuller(ts)
    print("\n=== Augmented Dickey-Fuller (ADF) Test ===")
    print(f"ADF Statistic = {adf_res[0]:.4f}, p-value = {adf_res[1]:.4f}")
    print("Series is", "Stationary" if adf_res[1] < 0.05 else "Non-Stationary (has Trend/Seasonality)")

    # Multiplicative Decomposition (since seasonal amplitude grows with trend)
    decomp_mul = seasonal_decompose(ts, model="multiplicative", period=12)
    print("\n=== Multiplicative Seasonal Indices (Jan - Dec) ===")
    seasonal_12 = decomp_mul.seasonal.iloc[:12]
    for dt, val in seasonal_12.items():
        print(f"  {dt.strftime('%b')}: {val:.4f}")

    # Plot Decomposition
    fig = decomp_mul.plot()
    fig.set_size_inches(11, 8)
    fig.suptitle("Time Series Decomposition (Multiplicative) - Air Passengers", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Q09_B_airpassengers_decomposition.png"), dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
