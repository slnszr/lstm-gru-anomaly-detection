import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


def plot_price_with_anomalies(dates, prices, anomaly_mask, anomaly_dates, anomaly_prices):
    """Fiyat grafiği + anomali noktaları."""
    
    fig, ax = plt.subplots(figsize=(14, 5))
    
    ax.plot(pd.to_datetime(dates), prices, 
            color="steelblue", linewidth=0.8, label="Close Price")
    
    ax.scatter(anomaly_dates, anomaly_prices,
               color="red", s=15, zorder=5, label=f"Anomali ({len(anomaly_dates)})")
    
    ax.set_title("Apple (AAPL) Hisse Fiyatı & Anomaliler", fontsize=14)
    ax.set_xlabel("Tarih")
    ax.set_ylabel("Fiyat ($)")
    ax.legend()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    plt.tight_layout()
    
    return fig


def plot_reconstruction_error(dates, errors, threshold, anomaly_mask):
    """Reconstruction error grafiği."""
    
    fig, ax = plt.subplots(figsize=(14, 4))
    
    ax.plot(pd.to_datetime(dates), errors,
            color="orange", linewidth=0.8, label="Reconstruction Error")
    
    ax.axhline(y=threshold, color="red", linestyle="--", 
               linewidth=1.5, label=f"Eşik: {threshold:.6f}")
    
    ax.fill_between(pd.to_datetime(dates), errors, threshold,
                    where=(errors > threshold),
                    color="red", alpha=0.3, label="Anomali Bölgesi")
    
    ax.set_title("Reconstruction Error", fontsize=14)
    ax.set_xlabel("Tarih")
    ax.set_ylabel("Hata")
    ax.legend()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    plt.tight_layout()
    
    return fig


def plot_training_loss(train_losses):
    """Eğitim loss grafiği."""
    
    fig, ax = plt.subplots(figsize=(8, 4))
    
    ax.plot(train_losses, color="purple", linewidth=1.5, marker="o", 
            markersize=3, label="Training Loss")
    ax.set_title("Eğitim Loss Eğrisi", fontsize=14)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.legend()
    plt.tight_layout()
    
    return fig


def plot_technical_indicators(df):
    """RSI, MACD ve Bollinger Bands grafikleri."""
    
    fig, axes = plt.subplots(3, 1, figsize=(14, 10))
    
    # RSI
    axes[0].plot(df["Date"], df["RSI"], color="purple", linewidth=0.8)
    axes[0].axhline(y=70, color="red", linestyle="--", alpha=0.7, label="Aşırı Alım (70)")
    axes[0].axhline(y=30, color="green", linestyle="--", alpha=0.7, label="Aşırı Satım (30)")
    axes[0].set_title("RSI (14)", fontsize=12)
    axes[0].set_ylabel("RSI")
    axes[0].legend()
    
    # MACD
    axes[1].plot(df["Date"], df["MACD"], color="blue", linewidth=0.8, label="MACD")
    axes[1].plot(df["Date"], df["MACD_Signal"], color="orange", linewidth=0.8, label="Signal")
    axes[1].bar(df["Date"], df["MACD_Hist"], color="gray", alpha=0.5, label="Histogram")
    axes[1].set_title("MACD", fontsize=12)
    axes[1].set_ylabel("MACD")
    axes[1].legend()
    
    # Bollinger Bands
    axes[2].plot(df["Date"], df["Close"], color="steelblue", linewidth=0.8, label="Close")
    axes[2].plot(df["Date"], df["BB_Upper"], color="red", linewidth=0.6, 
                 linestyle="--", label="Upper Band")
    axes[2].plot(df["Date"], df["BB_Lower"], color="green", linewidth=0.6, 
                 linestyle="--", label="Lower Band")
    axes[2].fill_between(df["Date"], df["BB_Upper"], df["BB_Lower"], 
                         alpha=0.1, color="gray")
    axes[2].set_title("Bollinger Bands (20)", fontsize=12)
    axes[2].set_ylabel("Fiyat ($)")
    axes[2].legend()
    
    plt.tight_layout()
    return fig


def plot_anomaly_summary(anomaly_dates, anomaly_prices):
    """Anomali özet tablosu."""
    
    # Aylara göre grupla
    anomaly_df = pd.DataFrame({
        "Date": anomaly_dates,
        "Price": anomaly_prices
    })
    anomaly_df["YearMonth"] = anomaly_df["Date"].dt.to_period("M")
    monthly = anomaly_df.groupby("YearMonth").size()
    
    fig, ax = plt.subplots(figsize=(12, 4))
    monthly.plot(kind="bar", ax=ax, color="tomato", edgecolor="black")
    ax.set_title("Aylara Göre Anomali Dağılımı", fontsize=14)
    ax.set_xlabel("Ay")
    ax.set_ylabel("Anomali Sayısı")
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    return fig