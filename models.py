import torch
import torch.nn as nn


class LSTMModel(nn.Module):
    def __init__(self, n_in=225, hidden=128, n_cls=48):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, num_layers=2, batch_first=True, dropout=0.3)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden, n_cls)

    def forward(self, x):                  # x: (batch, 48, 225)
        _, (h, _) = self.lstm(x)
        return self.fc(self.drop(h[-1]))


class TransformerModel(nn.Module):
    def __init__(self, n_in=225, d=128, heads=4, layers=3, n_cls=48, T=48):
        super().__init__()
        self.inp = nn.Linear(n_in, d)                       # 225 → 128
        self.pos = nn.Parameter(torch.randn(1, T, d) * 0.02)  # öğrenilebilir konum bilgisi
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=heads, dim_feedforward=256,
            dropout=0.2, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=layers)
        self.norm = nn.LayerNorm(d)
        self.fc = nn.Linear(d, n_cls)

    def forward(self, x):                  # x: (batch, 48, 225)
        h = self.inp(x) + self.pos         # kare vektörü + konum
        h = self.enc(h)                    # self-attention katmanları
        return self.fc(self.norm(h.mean(dim=1)))   # bütün karelerin ortalaması → sınıf puanları


MODELS = {"lstm": LSTMModel, "transformer": TransformerModel}