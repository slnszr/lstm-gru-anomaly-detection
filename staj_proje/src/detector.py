import time
import numpy as np
import pandas as pd
from src.data_loader import load_data, validate_data
from src.features import build_features, get_feature_columns
from src.model import AnomalyDetectorModel, GRUDetectorModel


def run_single_pipeline(filepath: str,
                        model_type: str = "LSTM",
                        window_size: int = 20,
                        hidden_size: int = 64,
                        epochs: int = 30,
                        sensitivity: float = 2.0) -> dict:
    """Tek model pipeline'ı çalıştırır."""

    print("=" * 50)
    print(f"🔍 {model_type} Anomali Tespit Pipeline")
    print("=" * 50)

    # 1. Veriyi yükle
    print("\n📂 Adım 1: Veri Yükleme")
    df = load_data(filepath)
    validate_data(df)

    # 2. Özellikleri ekle
    print("\n📊 Adım 2: Feature Engineering")
    df = build_features(df)

    # 3. Modeli hazırla
    print(f"\n🧠 Adım 3: {model_type} Modeli Hazırlanıyor")
    feature_cols = get_feature_columns()

    if model_type == "LSTM":
        detector = AnomalyDetectorModel(
            input_size=len(feature_cols),
            hidden_size=hidden_size,
            window_size=window_size
        )
    else:
        detector = GRUDetectorModel(
            input_size=len(feature_cols),
            hidden_size=hidden_size,
            window_size=window_size
        )
    detector.summary()

    # 4. Veriyi hazırla
    print("\n⚙️  Adım 4: Veri Hazırlanıyor")
    X_tensor = detector.prepare_data(df, feature_cols)

    # 5. Eğit (süreyi ölç)
    print(f"\n🚀 Adım 5: {model_type} Eğitimi")
    start_time = time.time()
    detector.train(X_tensor, epochs=epochs)
    train_time = time.time() - start_time
    print(f"⏱️  Eğitim süresi: {train_time:.1f} saniye")

    # 6. Anomali tespit
    print("\n🔍 Adım 6: Anomali Tespiti")
    errors = detector.compute_errors(X_tensor)
    threshold = detector.set_threshold(errors, sensitivity)
    anomaly_mask = detector.detect(errors)

    dates = df["Date"].values[window_size:]
    prices = df["Close"].values[window_size:]
    anomaly_dates = pd.to_datetime(dates[anomaly_mask])
    anomaly_prices = prices[anomaly_mask]

    print(f"\n📈 {model_type} Sonuçları:")
    print(f"   Eşik değeri   : {threshold:.6f}")
    print(f"   Anomali sayısı: {anomaly_mask.sum()}")
    print(f"   Anomali oranı : {anomaly_mask.mean()*100:.1f}%")
    print(f"   Eğitim süresi : {train_time:.1f}s")

    return {
        "model_type": model_type,
        "df": df,
        "detector": detector,
        "errors": errors,
        "threshold": threshold,
        "anomaly_mask": anomaly_mask,
        "anomaly_dates": anomaly_dates,
        "anomaly_prices": anomaly_prices,
        "dates": dates,
        "prices": prices,
        "feature_cols": feature_cols,
        "window_size": window_size,
        "train_time": train_time
    }


def run_comparison_pipeline(filepath: str,
                            window_size: int = 20,
                            hidden_size: int = 64,
                            epochs: int = 30,
                            sensitivity: float = 2.0) -> dict:
    """LSTM ve GRU'yu karşılaştırmalı çalıştırır."""

    print("\n🏆 LSTM vs GRU Karşılaştırma Başlıyor\n")

    lstm_results = run_single_pipeline(
        filepath, "LSTM", window_size, hidden_size, epochs, sensitivity
    )
    gru_results = run_single_pipeline(
        filepath, "GRU", window_size, hidden_size, epochs, sensitivity
    )

    # Karşılaştırma özeti
    lstm_mse = np.mean(lstm_results["errors"])
    gru_mse = np.mean(gru_results["errors"])
    winner = "LSTM" if lstm_mse < gru_mse else "GRU"

    print("\n" + "=" * 50)
    print("🏆 KARŞILAŞTIRMA SONUÇLARI")
    print("=" * 50)
    print(f"{'Metrik':<25} {'LSTM':>10} {'GRU':>10}")
    print("-" * 45)
    print(f"{'Ortalama MSE':<25} {lstm_mse:>10.6f} {gru_mse:>10.6f}")
    print(f"{'Anomali Sayısı':<25} {lstm_results['anomaly_mask'].sum():>10} {gru_results['anomaly_mask'].sum():>10}")
    print(f"{'Eğitim Süresi (s)':<25} {lstm_results['train_time']:>10.1f} {gru_results['train_time']:>10.1f}")
    print(f"\n🥇 Kazanan: {winner}")

    return {
        "lstm": lstm_results,
        "gru": gru_results,
        "winner": winner,
        "lstm_mse": lstm_mse,
        "gru_mse": gru_mse
    }