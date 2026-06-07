import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import numpy as np
import torch
import torch.nn as nn


# Veriyi oku
df = pd.read_csv("HistoricalQuotes.csv")
print("Ham veri:")
print(df.head(2))
print(df.columns.tolist())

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

print("\nTemizlenmiş veri:")
print(df.shape)
print(df.head())
print(df.dtypes)

#adım 2: görselleştirme
plt.figure(figsize=(14, 5))
plt.plot(df["Date"], df["Close"], color="steelblue", linewidth=0.8)
plt.title("Apple (AAPL) Hisse Fiyatı - 2010 to 2020")
plt.xlabel("Tarih")
plt.ylabel("Fiyat ($)")
plt.tight_layout()
plt.savefig("aapl_price.png")
plt.show()
print("Grafik kaydedildi!")

#adım 3: normalizasyon
scaler = MinMaxScaler()
df["Close_scaled"] = scaler.fit_transform(df[["Close"]])

print("\nNormalize edilmiş ilk 5 değer:")
print(df[["Date", "Close", "Close_scaled"]].head())
print("\nMin:", df["Close_scaled"].min())
print("Max:", df["Close_scaled"].max())



# Sliding window fonksiyonu
def create_sequences(data, window_size=20):
    X = []
    for i in range(len(data) - window_size):
        X.append(data[i:i + window_size])
    return np.array(X)

# Sequence'leri oluştur
window_size = 20
data = df["Close_scaled"].values
X = create_sequences(data, window_size)

print(f"\nWindow size: {window_size}")
print(f"X shape: {X.shape}")
print(f"İlk sequence:\n{X[0]}")


# LSTM Autoencoder modeli
class LSTMAutoencoder(nn.Module):
    def __init__(self, input_size=1, hidden_size=32, num_layers=2):
        super(LSTMAutoencoder, self).__init__()
        
        # Encoder: veriyi sıkıştırır
        self.encoder = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )
        
        # Decoder: veriyi yeniden oluşturur
        self.decoder = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )
        
        # Son katman: hidden_size → 1 değer
        self.output_layer = nn.Linear(hidden_size, input_size)
    
    def forward(self, x):
        # Encode
        _, (hidden, _) = self.encoder(x)
        
        # Hidden state'i decoder'a hazırla
        repeated = hidden[-1].unsqueeze(1).repeat(1, x.size(1), 1)
        
        # Decode
        decoded, _ = self.decoder(repeated)
        
        # Çıktı
        out = self.output_layer(decoded)
        return out

# Modeli oluştur ve kontrol et
model = LSTMAutoencoder()
print("\nModel:")
print(model)
print(f"\nToplam parametre sayısı: {sum(p.numel() for p in model.parameters()):,}")



# Veriyi PyTorch tensor'a çevir
# X shape: (2498, 20) → (2498, 20, 1) olması lazım
X_tensor = torch.FloatTensor(X).unsqueeze(-1)
print(f"\nTensor shape: {X_tensor.shape}")

# Eğitim parametreleri
epochs = 20
learning_rate = 0.001
batch_size = 32

# Loss ve optimizer
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

# DataLoader
dataset = torch.utils.data.TensorDataset(X_tensor, X_tensor)
loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

# Eğitim döngüsü
print("\nEğitim başlıyor...")
for epoch in range(epochs):
    total_loss = 0
    for batch_x, batch_y in loader:
        optimizer.zero_grad()
        output = model(batch_x)
        loss = criterion(output, batch_y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    
    avg_loss = total_loss / len(loader)
    if (epoch + 1) % 5 == 0:
        print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.6f}")

print("\nEğitim tamamlandı!")

# Anomali tespiti
model.eval()
with torch.no_grad():
    reconstructed = model(X_tensor)

# Reconstruction error hesapla (her pencere için)
errors = torch.mean((X_tensor - reconstructed) ** 2, dim=(1, 2)).numpy()

# Eşik değeri: ortalama + 2 standart sapma
threshold = np.mean(errors) + 2 * np.std(errors)
print(f"\nOrtalama hata: {np.mean(errors):.6f}")
print(f"Eşik değeri: {threshold:.6f}")
print(f"Anomali sayısı: {np.sum(errors > threshold)}")

# Görselleştir
dates_plot = df["Date"].values[window_size:]

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8))

# Fiyat grafiği
ax1.plot(dates_plot, df["Close"].values[window_size:], color="steelblue", linewidth=0.8)
ax1.set_title("Apple Hisse Fiyatı")
ax1.set_ylabel("Fiyat ($)")

# Anomalileri işaretle
anomaly_mask = errors > threshold
ax1.scatter(dates_plot[anomaly_mask],
            df["Close"].values[window_size:][anomaly_mask],
            color="red", s=10, zorder=5, label="Anomali")
ax1.legend()

# Reconstruction error grafiği
ax2.plot(dates_plot, errors, color="orange", linewidth=0.8)
ax2.axhline(y=threshold, color="red", linestyle="--", label=f"Eşik: {threshold:.6f}")
ax2.set_title("Reconstruction Error")
ax2.set_ylabel("Hata")
ax2.legend()

plt.tight_layout()
plt.savefig("anomaly_detection.png")
plt.show()
print("Anomali grafiği kaydedildi!")

# Anomali tarihlerini yazdır
anomaly_dates = df["Date"].values[window_size:][anomaly_mask]
anomaly_prices = df["Close"].values[window_size:][anomaly_mask]

print("\n📅 Tespit Edilen Anomali Tarihleri:")
print("-" * 40)
for date, price in zip(anomaly_dates, anomaly_prices):
    print(f"{pd.Timestamp(date).strftime('%Y-%m-%d')}  →  ${price:.2f}")