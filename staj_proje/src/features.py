import pandas as pd
import numpy as np


def add_rsi(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """Relative Strength Index (RSI) hesaplar."""
    
    delta = df["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    
    avg_gain = gain.rolling(window=period).mean()
    avg_loss = loss.rolling(window=period).mean()
    
    rs = avg_gain / avg_loss
    df["RSI"] = 100 - (100 / (1 + rs))
    
    print("✅ RSI hesaplandı")
    return df


def add_macd(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """MACD ve Signal Line hesaplar."""
    
    ema_fast = df["Close"].ewm(span=fast, adjust=False).mean()
    ema_slow = df["Close"].ewm(span=slow, adjust=False).mean()
    
    df["MACD"] = ema_fast - ema_slow
    df["MACD_Signal"] = df["MACD"].ewm(span=signal, adjust=False).mean()
    df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]
    
    print("✅ MACD hesaplandı")
    return df


def add_bollinger_bands(df: pd.DataFrame, period: int = 20) -> pd.DataFrame:
    """Bollinger Bands hesaplar."""
    
    df["BB_Mid"] = df["Close"].rolling(window=period).mean()
    std = df["Close"].rolling(window=period).std()
    df["BB_Upper"] = df["BB_Mid"] + (2 * std)
    df["BB_Lower"] = df["BB_Mid"] - (2 * std)
    df["BB_Width"] = (df["BB_Upper"] - df["BB_Lower"]) / df["BB_Mid"]
    
    print("✅ Bollinger Bands hesaplandı")
    return df


def add_volume_features(df: pd.DataFrame) -> pd.DataFrame:
    """Volume bazlı özellikler ekler."""
    
    df["Volume_MA"] = df["Volume"].rolling(window=20).mean()
    df["Volume_Ratio"] = df["Volume"] / df["Volume_MA"]
    
    print("✅ Volume özellikleri hesaplandı")
    return df


def add_price_features(df: pd.DataFrame) -> pd.DataFrame:
    """Fiyat bazlı özellikler ekler."""
    
    df["Daily_Return"] = df["Close"].pct_change()
    df["High_Low_Range"] = (df["High"] - df["Low"]) / df["Close"]
    df["Close_Open_Range"] = (df["Close"] - df["Open"]) / df["Open"]
    
    print("✅ Fiyat özellikleri hesaplandı")
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Tüm özellikleri ekler ve NaN satırları temizler."""
    
    print("\n📊 Özellikler hesaplanıyor...")
    df = add_rsi(df)
    df = add_macd(df)
    df = add_bollinger_bands(df)
    df = add_volume_features(df)
    df = add_price_features(df)
    
    # NaN satırları temizle (indikatörler ilk N satırda NaN üretir)
    before = len(df)
    df = df.dropna().reset_index(drop=True)
    after = len(df)
    
    print(f"✅ {before - after} NaN satır temizlendi, {after} satır kaldı")
    print(f"📐 Toplam özellik sayısı: {len(get_feature_columns())}")
    
    return df


def get_feature_columns() -> list:
    """Model için kullanılacak özelliklerin listesi."""
    return [
        "Close", "Volume",
        "RSI",
        "MACD", "MACD_Signal", "MACD_Hist",
        "BB_Mid", "BB_Upper", "BB_Lower", "BB_Width",
        "Volume_Ratio",
        "Daily_Return", "High_Low_Range", "Close_Open_Range"
    ]