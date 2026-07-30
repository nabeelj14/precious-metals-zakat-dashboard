# ⚡ Precious Metals Portfolio, Zakat & Multi-Model Forecasting Engine

A modern desktop application built with Python and CustomTkinter designed to track physical precious metal holdings (Gold and Silver), calculate Islamic Zakat obligations based on live spot prices and Hawl (1 lunar year) rules, and forecast multi-day price trajectories using an ensemble of Machine Learning models.

---

## 🌟 Key Features

* **Real-Time Portfolio Tracking:** Automatically fetches live Gold and Silver spot prices (`GC=F`, `SI=F`) via `yfinance` to calculate total valuation, average cost per gram, and unrealized P/L.
* **Islamic Zakat Calculator:**
  * Dynamic Nisab evaluation based on the standard 595g Silver threshold.
  * Interactive **Hawl Filter** to isolate assets held for >= 354 days (1 lunar year) before computing the 2.5% Zakat obligation.
* **Multi-Model AI Comparison Engine:**
  * **Module A (PyTorch LSTM):** Deep learning recurrent neural network trained on sequence lookback windows.
  * **Module B (HistGradientBoosting):** Multi-feature decision tree regressor incorporating macro market drivers (U.S. Dollar Index `UUP`, S&P 500 `^GSPC`) and technical indicators (`RSI`, `MACD`, `EMA`).
  * **Module C (Moving Average Trend):** Statistical baseline projecting 30-day drift from a moving average trajectory.
* **Real-Time Backtest Evaluation:** Evaluates holdout test splits during training to display live **Accuracy %** and **MAE (Mean Absolute Error)** for each model directly on the dashboard.
* **Interactive Matplotlib Visualizations:** Embedded dark-mode charts showing allocation pie charts, historical purchase distributions, and multi-model forecast overlays.

---

## 🛠️ Tech Stack

* **GUI Framework:** `CustomTkinter`
* **Machine Learning & AI:** `PyTorch` (LSTM), `scikit-learn` (`HistGradientBoostingRegressor`)
* **Financial Data & Analytics:** `yfinance`, `pandas`, `numpy`
* **Data Visualization:** `matplotlib`
* **Data Storage Parsing:** `openpyxl` (Excel sheet processing)

---

## 🚀 Getting Started

### Prerequisites

Ensure you have Python 3.9+ installed. Install the required dependencies:

```bash
pip install customtkinter pandas numpy matplotlib yfinance scikit-learn openpyxl torch
