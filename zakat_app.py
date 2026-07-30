import os
import threading
import tkinter as tk
from datetime import datetime, timedelta
import customtkinter as ctk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import MinMaxScaler
import yfinance as yf

# Optional PyTorch Import with Fallback
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

# Appearance Setup
ctk.set_appearance_mode("Dark")


# ==========================================
# MODEL 1: PYTORCH LSTM NEURAL NETWORK
# ==========================================
if TORCH_AVAILABLE:
    class PriceLSTM(nn.Module):
        def __init__(self, input_size=1, hidden_layer_size=64, output_size=1):
            super().__init__()
            self.lstm = nn.LSTM(input_size, hidden_layer_size, batch_first=True, num_layers=2)
            self.linear = nn.Linear(hidden_layer_size, output_size)

        def forward(self, input_seq):
            lstm_out, _ = self.lstm(input_seq)
            predictions = self.linear(lstm_out[:, -1, :])
            return predictions


def train_lstm_model(df_macro, target_col="Gold", forecast_days=30, seq_length=30):
    """Trains PyTorch LSTM and calculates backtest MAE/Accuracy on a holdout test split."""
    if not TORCH_AVAILABLE or df_macro.empty or target_col not in df_macro:
        return None, 0.0, 0.0
    try:
        data = df_macro[[target_col]].dropna().values
        if len(data) <= seq_length + 30:
            return None, 0.0, 0.0

        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_data = scaler.fit_transform(data)

        X, y = [], []
        for i in range(len(scaled_data) - seq_length):
            X.append(scaled_data[i:i + seq_length])
            y.append(scaled_data[i + seq_length])

        X = torch.tensor(np.array(X), dtype=torch.float32)
        y = torch.tensor(np.array(y), dtype=torch.float32)

        # Train/Test Split (Last 30 days for Backtest evaluation)
        X_train, X_test = X[:-30], X[-30:]
        y_train, y_test = y[:-30], y[-30:]

        model = PriceLSTM(input_size=1, hidden_layer_size=64, output_size=1)
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

        model.train()
        for _ in range(60):
            optimizer.zero_grad()
            y_pred = model(X_train)
            loss = criterion(y_pred, y_train)
            loss.backward()
            optimizer.step()

        # Evaluate on Test Split
        model.eval()
        with torch.no_grad():
            test_preds = model(X_test).numpy()

        test_actuals_usd = scaler.inverse_transform(y_test.numpy()).flatten()
        test_preds_usd = scaler.inverse_transform(test_preds).flatten()

        mae = float(mean_absolute_error(test_actuals_usd, test_preds_usd))
        mape = float(np.mean(np.abs((test_actuals_usd - test_preds_usd) / test_actuals_usd)) * 100)
        accuracy_pct = max(0.0, round(100.0 - mape, 1))

        # Retrain on full dataset for future forecasting
        model.train()
        for _ in range(40):
            optimizer.zero_grad()
            y_pred = model(X)
            loss = criterion(y_pred, y)
            loss.backward()
            optimizer.step()

        model.eval()
        current_seq = scaled_data[-seq_length:].copy()
        predictions_scaled = []

        for _ in range(forecast_days):
            seq_tensor = torch.tensor(current_seq.reshape(1, seq_length, 1), dtype=torch.float32)
            with torch.no_grad():
                pred = model(seq_tensor).item()
            predictions_scaled.append(pred)
            current_seq = np.append(current_seq[1:], [[pred]], axis=0)

        predictions_usd = scaler.inverse_transform(np.array(predictions_scaled).reshape(-1, 1)).flatten()
        future_dates = [df_macro.index[-1] + timedelta(days=i + 1) for i in range(forecast_days)]
        df_forecast = pd.DataFrame({"Date": future_dates, "Predicted_Close": predictions_usd})

        return df_forecast, accuracy_pct, mae
    except Exception as e:
        print(f"LSTM error on {target_col}: {e}")
        return None, 0.0, 0.0


# ==========================================
# MODEL 2: HIST GRADIENT BOOSTING REGRESSOR
# ==========================================
def train_gradient_boosting_model(df_macro, target_col="Gold", forecast_days=30):
    """Trains Gradient Boosting and calculates Backtest Accuracy/MAE metrics."""
    try:
        if df_macro.empty or target_col not in df_macro:
            return None, 0.0, 0.0

        data = df_macro.copy()
        data["EMA_12"] = data[target_col].ewm(span=12, adjust=False).mean()
        data["EMA_26"] = data[target_col].ewm(span=26, adjust=False).mean()
        data["MACD"] = data["EMA_12"] - data["EMA_26"]
        
        delta = data[target_col].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / (loss + 1e-9)
        data["RSI"] = 100 - (100 / (1 + rs))

        data["Lag_1"] = data[target_col].shift(1)
        data["Lag_5"] = data[target_col].shift(5)
        data.dropna(inplace=True)

        feature_cols = [col for col in ["USD_Index", "SP500", "EMA_12", "EMA_26", "MACD", "RSI", "Lag_1", "Lag_5"] if col in data.columns]
        X = data[feature_cols]
        y = data[target_col]

        if len(X) <= 30:
            return None, 0.0, 0.0

        # Backtest Accuracy Calculation on Test Split
        X_train, X_test = X.iloc[:-30], X.iloc[-30:]
        y_train, y_test = y.iloc[:-30], y.iloc[-30:]

        eval_model = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, random_state=42)
        eval_model.fit(X_train, y_train)
        y_pred_test = eval_model.predict(X_test)

        mae = float(mean_absolute_error(y_test, y_pred_test))
        mape = float(np.mean(np.abs((y_test - y_pred_test) / y_test)) * 100)
        accuracy_pct = max(0.0, round(100.0 - mape, 1))

        # Full Model Fit for Future Predictions
        full_model = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, random_state=42)
        full_model.fit(X, y)

        last_row = X.iloc[-1:].copy()
        predictions = []

        for _ in range(forecast_days):
            pred_price = full_model.predict(last_row)[0]
            predictions.append(pred_price)

            last_row["Lag_5"] = last_row["Lag_1"]
            last_row["Lag_1"] = pred_price
            last_row["EMA_12"] = (pred_price * (2 / 13)) + (last_row["EMA_12"].values[0] * (1 - (2 / 13)))
            last_row["EMA_26"] = (pred_price * (2 / 27)) + (last_row["EMA_26"].values[0] * (1 - (2 / 27)))
            last_row["MACD"] = last_row["EMA_12"] - last_row["EMA_26"]

        future_dates = [data.index[-1] + timedelta(days=i + 1) for i in range(forecast_days)]
        df_forecast = pd.DataFrame({"Date": future_dates, "Predicted_Close": predictions})

        return df_forecast, accuracy_pct, mae
    except Exception as e:
        print(f"Gradient boosting error on {target_col}: {e}")
        return None, 0.0, 0.0


# ==========================================
# MODEL 3: MOVING AVERAGE TREND BASELINE
# ==========================================
def train_ma_trend_model(df_macro, target_col="Gold", forecast_days=30):
    """Calculates MA Drift Baseline and evaluates historical test error."""
    try:
        if df_macro.empty or target_col not in df_macro:
            return None, 0.0, 0.0
        series = df_macro[target_col].dropna()
        if len(series) <= 60:
            return None, 0.0, 0.0

        # Backtest calculation
        train_series = series.iloc[:-30]
        test_series = series.iloc[-30:]
        ma_30_train = train_series.rolling(30).mean().iloc[-1]
        last_train_price = train_series.iloc[-1]
        daily_drift_train = (last_train_price - ma_30_train) / 30

        test_preds = [last_train_price + (daily_drift_train * (i + 1)) for i in range(30)]
        mae = float(mean_absolute_error(test_series.values, test_preds))
        mape = float(np.mean(np.abs((test_series.values - test_preds) / test_series.values)) * 100)
        accuracy_pct = max(0.0, round(100.0 - mape, 1))

        # Full forecast
        ma_30 = series.rolling(30).mean().iloc[-1]
        last_price = series.iloc[-1]
        daily_drift = (last_price - ma_30) / 30

        predictions = [last_price + (daily_drift * (i + 1)) for i in range(forecast_days)]
        future_dates = [series.index[-1] + timedelta(days=i + 1) for i in range(forecast_days)]
        df_forecast = pd.DataFrame({"Date": future_dates, "Predicted_Close": predictions})

        return df_forecast, accuracy_pct, mae
    except Exception as e:
        print(f"MA Trend error on {target_col}: {e}")
        return None, 0.0, 0.0


# ==========================================
# DATA FETCHING & PARSING
# ==========================================
def fetch_macro_data():
    try:
        tickers = {"GC=F": "Gold", "SI=F": "Silver", "UUP": "USD_Index", "^GSPC": "SP500"}
        combined_df = pd.DataFrame()

        for symbol, name in tickers.items():
            tk_data = yf.Ticker(symbol).history(period="2y", interval="1d")
            if not tk_data.empty:
                combined_df[name] = tk_data["Close"]

        combined_df = combined_df.ffill().bfill()
        return combined_df

    except Exception as e:
        print(f"Error fetching macro data: {e}")
        return pd.DataFrame()


def fetch_live_prices():
    try:
        gold_ticker = yf.Ticker("GC=F")
        silver_ticker = yf.Ticker("SI=F")
        gold_hist = gold_ticker.history(period="1d")
        silver_hist = silver_ticker.history(period="1d")

        if gold_hist.empty or silver_hist.empty:
            raise ValueError("Price history empty.")

        gold_price_oz = float(gold_hist["Close"].iloc[-1])
        silver_price_oz = float(silver_hist["Close"].iloc[-1])

        return gold_price_oz / 31.1034768, silver_price_oz / 31.1034768, gold_price_oz, silver_price_oz
    except Exception as e:
        print(f"yfinance live fetch error: {e}")
        return None, None, None, None


def load_excel_data():
    try:
        df = pd.read_excel("Book1.xlsx", sheet_name="Sheet4", header=None)
        for row_idx in range(len(df)):
            for col_idx in range(len(df.columns)):
                cell_value = str(df.iloc[row_idx, col_idx]).strip()
                if cell_value.lower() == "total gm":
                    return float(df.iloc[row_idx, col_idx + 1]), float(df.iloc[row_idx, col_idx + 2])
        raise ValueError("Could not find 'Total gm' in Sheet4.")
    except Exception as e:
        raise Exception(f"Ensure 'Book1.xlsx' exists.\nError: {e}")


def load_purchase_history():
    try:
        df = pd.read_excel("Book1.xlsx", sheet_name="Sheet4", header=None)
        silver_records, gold_records = [], []

        for r in range(1, 20):
            d_s, q_s, c_s = df.iloc[r, 0], df.iloc[r, 1], df.iloc[r, 3]
            if pd.notna(d_s) and pd.notna(c_s):
                try:
                    parsed_dt = pd.to_datetime(d_s)
                    silver_records.append({"Date": parsed_dt.strftime("%Y-%m-%d"), "DateTime": parsed_dt, "Cost": float(str(c_s).replace("$", "").replace(",", "").strip()), "Grams": float(q_s) * 31.1034768 if pd.notna(q_s) else 0.0})
                except Exception: pass

            d_g, q_g, c_g = df.iloc[r, 9], df.iloc[r, 10], df.iloc[r, 12]
            if pd.notna(d_g) and pd.notna(c_g):
                try:
                    parsed_dt = pd.to_datetime(d_g)
                    gold_records.append({"Date": parsed_dt.strftime("%Y-%m-%d"), "DateTime": parsed_dt, "Cost": float(str(c_g).replace("$", "").replace(",", "").strip()), "Grams": float(q_g) if pd.notna(q_g) else 0.0})
                except Exception: pass

        df_silver, df_gold = pd.DataFrame(silver_records), pd.DataFrame(gold_records)
        if not df_silver.empty: df_silver["CumGrams"] = df_silver["Grams"].cumsum()
        if not df_gold.empty: df_gold["CumGrams"] = df_gold["Grams"].cumsum()
        return df_silver, df_gold
    except Exception:
        return pd.DataFrame(), pd.DataFrame()


def calculate_milestone_dates(df, thresholds):
    milestones = {}
    if df.empty: return milestones
    for t in thresholds:
        match = df[df["CumGrams"] >= t]
        milestones[t] = match.iloc[0]["Date"] if not match.empty else "Not Reached"
    return milestones


# ==========================================
# UI COMPONENTS
# ==========================================
class NeonMetricCard(ctk.CTkFrame):
    def __init__(self, parent, title, value="$0.00", subtitle="", accent_color="#3B82F6"):
        super().__init__(parent, fg_color="#121520", corner_radius=16, border_width=1, border_color="#1E2333")
        self.accent_bar = ctk.CTkFrame(self, fg_color=accent_color, height=3, corner_radius=2)
        self.accent_bar.pack(fill="x", padx=16, pady=(12, 0))

        self.title_label = ctk.CTkLabel(self, text=title.upper(), font=ctk.CTkFont(family="Inter", size=10, weight="bold"), text_color="#6B7280")
        self.title_label.pack(anchor="w", padx=16, pady=(8, 2))

        self.value_label = ctk.CTkLabel(self, text=value, font=ctk.CTkFont(family="Inter", size=20, weight="bold"), text_color="#FFFFFF")
        self.value_label.pack(anchor="w", padx=16, pady=0)

        self.sub_label = ctk.CTkLabel(self, text=subtitle, font=ctk.CTkFont(family="Inter", size=11), text_color="#9CA3AF")
        self.sub_label.pack(anchor="w", padx=16, pady=(2, 12))

    def update_metrics(self, value, subtitle="", accent_color=None):
        self.value_label.configure(text=value)
        if accent_color: self.accent_bar.configure(fg_color=accent_color)
        if subtitle: self.sub_label.configure(text=subtitle)


# ==========================================
# MAIN APPLICATION WINDOW
# ==========================================
class ZakatApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Precious Metals Portfolio & Multi-Model Forecasting Engine")
        self.geometry("1280x940")
        self.configure(fg_color="#0B0D14")

        self.last_sync_data = {}

        # Top Bar
        self.top_bar = ctk.CTkFrame(self, fg_color="#121520", corner_radius=0, height=70)
        self.top_bar.pack(fill="x", side="top")

        self.app_title = ctk.CTkLabel(self.top_bar, text="⚡ MULTI-MODEL METALS FORECAST & ZAKAT DASHBOARD", font=ctk.CTkFont(family="Inter", size=17, weight="bold"), text_color="#FFFFFF")
        self.app_title.pack(side="left", padx=25, pady=20)

        self.sync_button = ctk.CTkButton(self.top_bar, text="Sync & Run Multi-Model AI", font=ctk.CTkFont(family="Inter", size=12, weight="bold"), fg_color="#3B82F6", hover_color="#2563EB", text_color="#FFFFFF", corner_radius=10, command=self.start_sync_thread)
        self.sync_button.pack(side="right", padx=25, pady=18)

        # Tabs
        self.tabview = ctk.CTkTabview(self, fg_color="#0B0D14", segmented_button_fg_color="#121520", segmented_button_selected_color="#3B82F6")
        self.tabview.pack(fill="both", expand=True, padx=25, pady=15)

        self.tab_overview = self.tabview.add("Overview & Zakat")
        self.tab_analytics = self.tabview.add("Analytics & Allocation")
        self.tab_multi_model = self.tabview.add("📊 Multi-Model Comparison Engine")

        self.setup_overview_tab()
        self.setup_analytics_tab()
        self.setup_multi_model_tab()

        self.canvas_analytics, self.canvas_multi = None, None
        self.current_fig_analytics, self.current_fig_multi = None, None

    def setup_overview_tab(self):
        self.cards_frame = ctk.CTkFrame(self.tab_overview, fg_color="transparent")
        self.cards_frame.pack(fill="x", pady=5)
        self.cards_frame.grid_columnconfigure((0, 1, 2, 3), weight=1, uniform="group1")

        self.card_zakat = NeonMetricCard(self.cards_frame, title="Zakat Owed (2.5%)", value="$0.00", subtitle="Hawl Filter: Off", accent_color="#10B981")
        self.card_zakat.grid(row=0, column=0, padx=6, pady=6, sticky="nsew")

        self.card_portfolio = NeonMetricCard(self.cards_frame, title="Portfolio Value", value="$0.00", subtitle="Combined Valuation", accent_color="#3B82F6")
        self.card_portfolio.grid(row=0, column=1, padx=6, pady=6, sticky="nsew")

        self.card_pl = NeonMetricCard(self.cards_frame, title="Unrealized P/L", value="$0.00", subtitle="0.00% Return", accent_color="#10B981")
        self.card_pl.grid(row=0, column=2, padx=6, pady=6, sticky="nsew")

        self.card_gsr = NeonMetricCard(self.cards_frame, title="Gold / Silver Ratio", value="0.0", subtitle="Spot Ratio", accent_color="#8B5CF6")
        self.card_gsr.grid(row=0, column=3, padx=6, pady=6, sticky="nsew")

        self.cards_frame_2 = ctk.CTkFrame(self.tab_overview, fg_color="transparent")
        self.cards_frame_2.pack(fill="x", pady=5)
        self.cards_frame_2.grid_columnconfigure((0, 1, 2, 3), weight=1, uniform="group2")

        self.card_gold = NeonMetricCard(self.cards_frame_2, title="Gold Holdings", value="0.00 g", accent_color="#F59E0B")
        self.card_gold.grid(row=0, column=0, padx=6, pady=6, sticky="nsew")

        self.card_silver = NeonMetricCard(self.cards_frame_2, title="Silver Holdings", value="0.00 g", accent_color="#3B82F6")
        self.card_silver.grid(row=0, column=1, padx=6, pady=6, sticky="nsew")

        self.card_gold_cost = NeonMetricCard(self.cards_frame_2, title="Gold Avg Cost", value="$0.00 /g", accent_color="#F59E0B")
        self.card_gold_cost.grid(row=0, column=2, padx=6, pady=6, sticky="nsew")

        self.card_silver_cost = NeonMetricCard(self.cards_frame_2, title="Silver Avg Cost", value="$0.00 /g", accent_color="#3B82F6")
        self.card_silver_cost.grid(row=0, column=3, padx=6, pady=6, sticky="nsew")

        self.control_box = ctk.CTkFrame(self.tab_overview, fg_color="#121520", corner_radius=16, border_width=1, border_color="#1E2333")
        self.control_box.pack(fill="x", pady=12)

        self.hawl_switch = ctk.CTkSwitch(self.control_box, text="Apply Hawl Filter (Assets Held ≥ 354 Days)", font=ctk.CTkFont(family="Inter", size=12, weight="bold"), command=self.recalculate_ui)
        self.hawl_switch.pack(side="left", padx=20, pady=16)

    def setup_analytics_tab(self):
        self.milestone_frame = ctk.CTkFrame(self.tab_analytics, fg_color="#121520", corner_radius=16, border_width=1, border_color="#1E2333")
        self.milestone_frame.pack(fill="x", pady=(10, 5), padx=5)

        self.milestone_label = ctk.CTkLabel(self.milestone_frame, text="🏆 WEIGHT ACCUMULATION MILESTONES\nClick Sync to populate milestone history.", font=ctk.CTkFont(family="Inter", size=12, weight="bold"), text_color="#3B82F6")
        self.milestone_label.pack(padx=15, pady=14)

        self.chart_frame = ctk.CTkFrame(self.tab_analytics, fg_color="#121520", corner_radius=16, border_width=1, border_color="#1E2333")
        self.chart_frame.pack(fill="both", expand=True, pady=5, padx=5)

    def setup_multi_model_tab(self):
        self.multi_kpi_frame = ctk.CTkFrame(self.tab_multi_model, fg_color="transparent")
        self.multi_kpi_frame.pack(fill="x", pady=5)
        self.multi_kpi_frame.grid_columnconfigure((0, 1, 2), weight=1, uniform="group_models")

        self.card_mod_lstm = NeonMetricCard(self.multi_kpi_frame, title="Module A: PyTorch LSTM", value="Gold: $0 / Silver: $0", subtitle="Evaluating backtest...", accent_color="#EC4899")
        self.card_mod_lstm.grid(row=0, column=0, padx=6, pady=6, sticky="nsew")

        self.card_mod_hgb = NeonMetricCard(self.multi_kpi_frame, title="Module B: Gradient Boosting", value="Gold: $0 / Silver: $0", subtitle="Evaluating backtest...", accent_color="#3B82F6")
        self.card_mod_hgb.grid(row=0, column=1, padx=6, pady=6, sticky="nsew")

        self.card_mod_ma = NeonMetricCard(self.multi_kpi_frame, title="Module C: MA Trend Line", value="Gold: $0 / Silver: $0", subtitle="Evaluating backtest...", accent_color="#10B981")
        self.card_mod_ma.grid(row=0, column=2, padx=6, pady=6, sticky="nsew")

        self.multi_chart_frame = ctk.CTkFrame(self.tab_multi_model, fg_color="#121520", corner_radius=16, border_width=1, border_color="#1E2333")
        self.multi_chart_frame.pack(fill="both", expand=True, pady=10, padx=5)

    def start_sync_thread(self):
        self.sync_button.configure(state="disabled", text="Evaluating 3 AI Models...")
        threading.Thread(target=self.sync_data, daemon=True).start()

    def sync_data(self):
        try:
            silver_g, gold_g = load_excel_data()
            live_gold_g, live_silver_g, live_gold_oz, live_silver_oz = fetch_live_prices()
            df_silver, df_gold = load_purchase_history()
            df_macro = fetch_macro_data()

            pred_lstm_gold, acc_lstm_g, mae_lstm_g = train_lstm_model(df_macro, target_col="Gold") if TORCH_AVAILABLE else (None, 0.0, 0.0)
            pred_lstm_silver, acc_lstm_s, mae_lstm_s = train_lstm_model(df_macro, target_col="Silver") if TORCH_AVAILABLE else (None, 0.0, 0.0)

            pred_hgb_gold, acc_hgb_g, mae_hgb_g = train_gradient_boosting_model(df_macro, target_col="Gold")
            pred_hgb_silver, acc_hgb_s, mae_hgb_s = train_gradient_boosting_model(df_macro, target_col="Silver")

            pred_ma_gold, acc_ma_g, mae_ma_g = train_ma_trend_model(df_macro, target_col="Gold")
            pred_ma_silver, acc_ma_s, mae_ma_s = train_ma_trend_model(df_macro, target_col="Silver")

            self.last_sync_data = {
                "silver_g": silver_g, "gold_g": gold_g,
                "live_gold_g": live_gold_g, "live_silver_g": live_silver_g,
                "live_gold_oz": live_gold_oz, "live_silver_oz": live_silver_oz,
                "df_silver": df_silver, "df_gold": df_gold, "df_macro": df_macro,
                "lstm_gold": pred_lstm_gold, "lstm_silver": pred_lstm_silver, "acc_lstm": round((acc_lstm_g + acc_lstm_s) / 2, 1), "mae_lstm_g": mae_lstm_g,
                "hgb_gold": pred_hgb_gold, "hgb_silver": pred_hgb_silver, "acc_hgb": round((acc_hgb_g + acc_hgb_s) / 2, 1), "mae_hgb_g": mae_hgb_g,
                "ma_gold": pred_ma_gold, "ma_silver": pred_ma_silver, "acc_ma": round((acc_ma_g + acc_ma_s) / 2, 1), "mae_ma_g": mae_ma_g
            }

            self.after(0, self.recalculate_ui)
        except Exception as e:
            self.after(0, self.handle_sync_error, str(e))

    def recalculate_ui(self):
        d = self.last_sync_data
        if not d: return

        gold_val = d["gold_g"] * d["live_gold_g"]
        silver_val = d["silver_g"] * d["live_silver_g"]
        total_val = gold_val + silver_val

        total_silver_cost = d["df_silver"]["Cost"].sum() if not d["df_silver"].empty else 0.0
        total_gold_cost = d["df_gold"]["Cost"].sum() if not d["df_gold"].empty else 0.0
        total_spent = total_silver_cost + total_gold_cost

        unrealized_pl = total_val - total_spent
        return_pct = (unrealized_pl / total_spent * 100) if total_spent > 0 else 0.0
        gsr = d["live_gold_g"] / d["live_silver_g"] if d["live_silver_g"] > 0 else 0.0

        nisab_usd = 595 * d["live_silver_g"]
        zakat_due = total_val * 0.025 if total_val >= nisab_usd else 0.0

        self.card_zakat.update_metrics(f"${zakat_due:,.2f}", subtitle=f"2.5% of ${total_val:,.2f}")
        self.card_portfolio.update_metrics(f"${total_val:,.2f}", subtitle=f"Spent: ${total_spent:,.2f}")
        self.card_pl.update_metrics(f"${unrealized_pl:+,.2f}", subtitle=f"Return: {return_pct:+.2f}%")
        self.card_gsr.update_metrics(f"{gsr:.1f}:1")

        self.card_gold.update_metrics(f"{d['gold_g']:,.2f} g", subtitle=f"Spot: ${d['live_gold_oz']:,.2f}/oz")
        self.card_silver.update_metrics(f"{d['silver_g']:,.2f} g", subtitle=f"Spot: ${d['live_silver_oz']:,.2f}/oz")

        if d.get("lstm_gold") is not None and d.get("lstm_silver") is not None:
            g_lstm, s_lstm = d["lstm_gold"]["Predicted_Close"].iloc[-1], d["lstm_silver"]["Predicted_Close"].iloc[-1]
            self.card_mod_lstm.update_metrics(f"G: ${g_lstm:,.0f} | S: ${s_lstm:,.2f}", subtitle=f"Accuracy: {d['acc_lstm']}% (MAE: ${d['mae_lstm_g']:.1f})")
        elif not TORCH_AVAILABLE:
            self.card_mod_lstm.update_metrics("PyTorch Not Installed", subtitle="pip install torch to unlock")

        if d.get("hgb_gold") is not None and d.get("hgb_silver") is not None:
            g_hgb, s_hgb = d["hgb_gold"]["Predicted_Close"].iloc[-1], d["hgb_silver"]["Predicted_Close"].iloc[-1]
            self.card_mod_hgb.update_metrics(f"G: ${g_hgb:,.0f} | S: ${s_hgb:,.2f}", subtitle=f"Accuracy: {d['acc_hgb']}% (MAE: ${d['mae_hgb_g']:.1f})")

        if d.get("ma_gold") is not None and d.get("ma_silver") is not None:
            g_ma, s_ma = d["ma_gold"]["Predicted_Close"].iloc[-1], d["ma_silver"]["Predicted_Close"].iloc[-1]
            self.card_mod_ma.update_metrics(f"G: ${g_ma:,.0f} | S: ${s_ma:,.2f}", subtitle=f"Accuracy: {d['acc_ma']}% (MAE: ${d['mae_ma_g']:.1f})")

        # Update Milestones
        silver_milestones = calculate_milestone_dates(d["df_silver"], [500, 1000, 1500])
        gold_milestones = calculate_milestone_dates(d["df_gold"], [10, 20, 30, 50])

        m_text = (
            f"⚪ SILVER MILESTONES:   500g ➔ {silver_milestones.get(500, 'N/A')}   |   "
            f"1000g ➔ {silver_milestones.get(1000, 'N/A')}   |   1500g ➔ {silver_milestones.get(1500, 'N/A')}\n"
            f"🟡 GOLD MILESTONES:     10g ➔ {gold_milestones.get(10, 'N/A')}   |   "
            f"20g ➔ {gold_milestones.get(20, 'N/A')}   |   30g ➔ {gold_milestones.get(30, 'N/A')}   |   50g ➔ {gold_milestones.get(50, 'N/A')}"
        )
        self.milestone_label.configure(text=m_text)

        # Plot both tabs
        self.plot_analytics(d["df_silver"], d["df_gold"], gold_val, silver_val)
        self.plot_multi_model_chart(d)
        self.sync_button.configure(state="normal", text="Sync & Run Multi-Model AI")

    def plot_analytics(self, df_silver, df_gold, gold_val, silver_val):
        if self.canvas_analytics: self.canvas_analytics.get_tk_widget().destroy()
        if self.current_fig_analytics: plt.close(self.current_fig_analytics)

        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11, 3.8), facecolor="#121520", gridspec_kw={"width_ratios": [1, 1, 0.8]})
        self.current_fig_analytics = fig
        fig.tight_layout(pad=3.0)

        if not df_silver.empty:
            ax1.bar(df_silver["Date"], df_silver["Cost"], color="#3B82F6", width=0.4)
            ax1.set_title("Silver Purchases ($)", color="#FFFFFF", fontsize=10, fontweight="bold", pad=10)
            ax1.tick_params(axis="x", rotation=45, colors="#9CA3AF", labelsize=7)
            ax1.tick_params(axis="y", colors="#9CA3AF", labelsize=7)
            ax1.set_facecolor("#0B0D14")
            for spine in ax1.spines.values(): spine.set_color("#1E2333")
            ax1.grid(axis="y", linestyle="--", alpha=0.15)

        if not df_gold.empty:
            ax2.bar(df_gold["Date"], df_gold["Cost"], color="#F59E0B", width=0.4)
            ax2.set_title("Gold Purchases ($)", color="#FFFFFF", fontsize=10, fontweight="bold", pad=10)
            ax2.tick_params(axis="x", rotation=45, colors="#9CA3AF", labelsize=7)
            ax2.tick_params(axis="y", colors="#9CA3AF", labelsize=7)
            ax2.set_facecolor("#0B0D14")
            for spine in ax2.spines.values(): spine.set_color("#1E2333")
            ax2.grid(axis="y", linestyle="--", alpha=0.15)

        if gold_val + silver_val > 0:
            labels = ["Gold", "Silver"]
            sizes = [gold_val, silver_val]
            colors = ["#F59E0B", "#3B82F6"]

            wedges, texts, autotexts = ax3.pie(
                sizes,
                labels=labels,
                autopct="%1.1f%%",
                startangle=140,
                colors=colors,
                textprops=dict(color="#FFFFFF", fontsize=8),
                wedgeprops=dict(width=0.38, edgecolor="#121520", linewidth=2),
            )
            for autotext in autotexts:
                autotext.set_color("#FFFFFF")
                autotext.set_weight("bold")
            ax3.set_title("Value Allocation", color="#FFFFFF", fontsize=10, fontweight="bold", pad=10)

        self.canvas_analytics = FigureCanvasTkAgg(fig, master=self.chart_frame)
        self.canvas_analytics.draw()
        self.canvas_analytics.get_tk_widget().pack(fill="both", expand=True, padx=12, pady=12)

    def plot_multi_model_chart(self, d):
        if self.canvas_multi: self.canvas_multi.get_tk_widget().destroy()
        if self.current_fig_multi: plt.close(self.current_fig_multi)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8), facecolor="#121520")
        self.current_fig_multi = fig
        fig.tight_layout(pad=3.0)

        hist = d["df_macro"].tail(60)

        # Gold Plot Overlay
        if "Gold" in hist.columns:
            ax1.plot(hist.index, hist["Gold"], color="#F59E0B", label="Historical ($/oz)", linewidth=2.0)
        if d.get("lstm_gold") is not None:
            ax1.plot(d["lstm_gold"]["Date"], d["lstm_gold"]["Predicted_Close"], color="#EC4899", linestyle="--", label="PyTorch LSTM", linewidth=1.8)
        if d.get("hgb_gold") is not None:
            ax1.plot(d["hgb_gold"]["Date"], d["hgb_gold"]["Predicted_Close"], color="#3B82F6", linestyle="--", label="Gradient Boosting", linewidth=1.8)
        if d.get("ma_gold") is not None:
            ax1.plot(d["ma_gold"]["Date"], d["ma_gold"]["Predicted_Close"], color="#10B981", linestyle="--", label="MA Trend Baseline", linewidth=1.8)

        ax1.set_title("Gold Multi-Model Forecast Overlay", color="#FFFFFF", fontsize=9, fontweight="bold", pad=10)
        ax1.set_facecolor("#0B0D14")
        ax1.tick_params(colors="#9CA3AF", labelsize=7, axis='both')
        ax1.legend(facecolor="#121520", edgecolor="#1E2333", labelcolor="white", fontsize=7)

        # Silver Plot Overlay
        if "Silver" in hist.columns:
            ax2.plot(hist.index, hist["Silver"], color="#3B82F6", label="Historical ($/oz)", linewidth=2.0)
        if d.get("lstm_silver") is not None:
            ax2.plot(d["lstm_silver"]["Date"], d["lstm_silver"]["Predicted_Close"], color="#EC4899", linestyle="--", label="PyTorch LSTM", linewidth=1.8)
        if d.get("hgb_silver") is not None:
            ax2.plot(d["hgb_silver"]["Date"], d["hgb_silver"]["Predicted_Close"], color="#3B82F6", linestyle="--", label="Gradient Boosting", linewidth=1.8)
        if d.get("ma_silver") is not None:
            ax2.plot(d["ma_silver"]["Date"], d["ma_silver"]["Predicted_Close"], color="#10B981", linestyle="--", label="MA Trend Baseline", linewidth=1.8)

        ax2.set_title("Silver Multi-Model Forecast Overlay", color="#FFFFFF", fontsize=9, fontweight="bold", pad=10)
        ax2.set_facecolor("#0B0D14")
        ax2.tick_params(colors="#9CA3AF", labelsize=7, axis='both')
        ax2.legend(facecolor="#121520", edgecolor="#1E2333", labelcolor="white", fontsize=7)

        self.canvas_multi = FigureCanvasTkAgg(fig, master=self.multi_chart_frame)
        self.canvas_multi.draw()
        self.canvas_multi.get_tk_widget().pack(fill="both", expand=True, padx=12, pady=12)

    def handle_sync_error(self, err):
        self.sync_button.configure(state="normal", text="Sync & Run Multi-Model AI")
        print("Sync Error:", err)


if __name__ == "__main__":
    app = ZakatApp()
    app.mainloop()