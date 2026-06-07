import pandas as pd
import numpy as np

def load_data(filepath: str) -> pd.DataFrame:
    """CSV dosyasını yükler ve temizler."""
    
    df = pd.read_csv(filepath)
    
    # Sütun isimlerindeki boşlukları temizle
    df.columns = df.columns.str.strip()
    
    # $ işaretini kaldır, float'a çevir
    for col in ["Close/Last", "Open", "High", "Low"]:
        df[col] = df[col].str.replace("$", "", regex=False).str.strip().astype(float)
    
    # Sütun ismini değiştir
    df = df.rename(columns={"Close/Last": "Close"})
    
    # Tarihi datetime'a çevir
    df["Date"] = pd.to_datetime(df["Date"])
    
    # Tarihe göre sırala
    df = df.sort_values("Date").reset_index(drop=True)
    
    print(f"✅ Veri yüklendi: {df.shape[0]} satır, {df.shape[1]} sütun")
    print(f"📅 Tarih aralığı: {df['Date'].min().date()} → {df['Date'].max().date()}")
    
    return df


def validate_data(df: pd.DataFrame) -> bool:
    """Verinin kalitesini kontrol eder."""
    
    issues = []
    
    # Eksik değer kontrolü
    missing = df.isnull().sum()
    if missing.any():
        issues.append(f"Eksik değerler: {missing[missing > 0].to_dict()}")
    
    # Negatif fiyat kontrolü
    for col in ["Close", "Open", "High", "Low"]:
        if (df[col] < 0).any():
            issues.append(f"Negatif değer: {col}")
    
    # High >= Low kontrolü
    if (df["High"] < df["Low"]).any():
        issues.append("High < Low olan satırlar var!")
    
    if issues:
        print("⚠️ Veri kalite sorunları:")
        for issue in issues:
            print(f"   - {issue}")
        return False
    
    print("✅ Veri kalitesi: Sorun yok!")
    return True