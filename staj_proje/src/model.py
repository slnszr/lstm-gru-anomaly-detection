import torch
import torch.nn as nn
import numpy as np
from sklearn.preprocessing import MinMaxScaler


class LSTMAutoencoder(nn.Module):
    """Çok özellikli LSTM Autoencoder anomali tespiti için."""
    
    def __init__(self, input_size: int, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.2):
        super(LSTMAutoencoder, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # Encoder
        self.encoder = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout
        )
        
        # Bottleneck — veriyi sıkıştır
        self.bottleneck = nn.Linear(hidden_size, hidden_size // 2)
        self.expand = nn.Linear(hidden_size // 2, hidden_size)
        
        # Decoder
        self.decoder = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout
        )
        
        # Çıktı katmanı
        self.output_layer = nn.Linear(hidden_size, input_size)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        # Encode
        _, (hidden, cell) = self.encoder(x)
        
        # Bottleneck
        compressed = self.relu(self.bottleneck(hidden[-1]))
        expanded = self.relu(self.expand(compressed))
        
        # Decoder için hazırla
        repeated = expanded.unsqueeze(1).repeat(1, x.size(1), 1)
        
        # Decode
        decoded, _ = self.decoder(repeated)
        
        # Çıktı
        out = self.output_layer(decoded)
        return out


class AnomalyDetectorModel:
    """Model eğitimi ve anomali tespitini yöneten sınıf."""
    
    def __init__(self, input_size: int, hidden_size: int = 64, 
                 num_layers: int = 2, window_size: int = 20):
        self.window_size = window_size
        self.scaler = MinMaxScaler()
        self.model = LSTMAutoencoder(input_size, hidden_size, num_layers)
        self.threshold = None
        self.train_losses = []
    
    def prepare_data(self, df, feature_columns: list):
        """Veriyi ölçekler ve sequence'lere böler."""
        
        data = df[feature_columns].values
        data_scaled = self.scaler.fit_transform(data)
        
        # Sliding window
        X = []
        for i in range(len(data_scaled) - self.window_size):
            X.append(data_scaled[i:i + self.window_size])
        
        X = np.array(X)
        X_tensor = torch.FloatTensor(X)
        
        print(f"✅ Veri hazırlandı: {X_tensor.shape}")
        return X_tensor
    
    def train(self, X_tensor, epochs: int = 30, 
              batch_size: int = 32, learning_rate: float = 0.001):
        """Modeli eğitir."""
        
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
        
        dataset = torch.utils.data.TensorDataset(X_tensor, X_tensor)
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=batch_size, shuffle=True
        )
        
        self.model.train()
        print(f"\n🚀 Eğitim başlıyor ({epochs} epoch)...")
        
        for epoch in range(epochs):
            total_loss = 0
            for batch_x, batch_y in loader:
                optimizer.zero_grad()
                output = self.model(batch_x)
                loss = criterion(output, batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                total_loss += loss.item()
            
            avg_loss = total_loss / len(loader)
            self.train_losses.append(avg_loss)
            scheduler.step()
            
            if (epoch + 1) % 5 == 0:
                print(f"   Epoch {epoch+1}/{epochs} → Loss: {avg_loss:.6f}")
        
        print("✅ Eğitim tamamlandı!")
    
    def compute_errors(self, X_tensor):
        """Her pencere için reconstruction error hesaplar."""
        
        self.model.eval()
        with torch.no_grad():
            reconstructed = self.model(X_tensor)
        
        errors = torch.mean(
            (X_tensor - reconstructed) ** 2, dim=(1, 2)
        ).numpy()
        
        return errors
    
    def set_threshold(self, errors, sensitivity: float = 2.0):
        """Anomali eşik değerini belirler."""
        self.threshold = np.mean(errors) + sensitivity * np.std(errors)
        return self.threshold
    
    def detect(self, errors):
        """Anomali maskesi döndürür."""
        if self.threshold is None:
            raise ValueError("Önce set_threshold() çağırın!")
        return errors > self.threshold
    
    def summary(self):
        """Model özetini yazdırır."""
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"\n📋 Model Özeti:")
        print(f"   Mimari: LSTM Autoencoder")
        print(f"   Hidden size: {self.model.hidden_size}")
        print(f"   Katman sayısı: {self.model.num_layers}")
        print(f"   Toplam parametre: {total_params:,}")
        print(f"   Window size: {self.window_size}")


class GRUAutoencoder(nn.Module):
    """GRU tabanlı Autoencoder — LSTM ile karşılaştırma için."""
    
    def __init__(self, input_size: int, hidden_size: int = 64, 
                 num_layers: int = 2, dropout: float = 0.2):
        super(GRUAutoencoder, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # Encoder
        self.encoder = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout
        )
        
        # Bottleneck
        self.bottleneck = nn.Linear(hidden_size, hidden_size // 2)
        self.expand = nn.Linear(hidden_size // 2, hidden_size)
        
        # Decoder
        self.decoder = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout
        )
        
        # Çıktı
        self.output_layer = nn.Linear(hidden_size, input_size)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        # Encode
        _, hidden = self.encoder(x)
        
        # Bottleneck
        compressed = self.relu(self.bottleneck(hidden[-1]))
        expanded = self.relu(self.expand(compressed))
        
        # Decoder için hazırla
        repeated = expanded.unsqueeze(1).repeat(1, x.size(1), 1)
        
        # Decode
        decoded, _ = self.decoder(repeated)
        
        # Çıktı
        out = self.output_layer(decoded)
        return out


class GRUDetectorModel(AnomalyDetectorModel):
    """GRU tabanlı anomali dedektörü."""
    
    def __init__(self, input_size: int, hidden_size: int = 64,
                 num_layers: int = 2, window_size: int = 20):
        super().__init__(input_size, hidden_size, num_layers, window_size)
        # LSTM modelini GRU ile değiştir
        self.model = GRUAutoencoder(input_size, hidden_size, num_layers)
    
    def summary(self):
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"\n📋 Model Özeti:")
        print(f"   Mimari: GRU Autoencoder")
        print(f"   Hidden size: {self.model.hidden_size}")
        print(f"   Katman sayısı: {self.model.num_layers}")
        print(f"   Toplam parametre: {total_params:,}")
        print(f"   Window size: {self.window_size}")