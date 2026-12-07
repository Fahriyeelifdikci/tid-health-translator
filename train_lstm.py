import argparse
import json
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from data import build_arrays


class LSTMModel(nn.Module):
    def __init__(self, n_in=225, hidden=128, n_cls=48):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, num_layers=2, batch_first=True, dropout=0.3)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden, n_cls)

    def forward(self, x):                 # x: (batch, 48, 225)
        _, (h, _) = self.lstm(x)          # h: son kare sonrası hafıza
        return self.fc(self.drop(h[-1]))  # (batch, sınıf sayısı) puanlar


def accuracy(model, loader):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for xb, yb in loader:
            correct += (model(xb).argmax(1) == yb).sum().item()
            total += len(yb)
    return correct / max(total, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    args = ap.parse_args()
    torch.manual_seed(42)

    X, y, split, classes = build_arrays()
    def loader(k, shuffle):
        ds = TensorDataset(torch.from_numpy(X[split[k]]), torch.from_numpy(y[split[k]]).long())
        return DataLoader(ds, batch_size=64, shuffle=shuffle)
    train_dl, val_dl, test_dl = loader("train", True), loader("val", False), loader("test", False)

    model = LSTMModel(n_cls=len(classes))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    os.makedirs("models", exist_ok=True)
    best = 0.0

    for ep in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in train_dl:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(yb)
        tr_acc, va_acc = accuracy(model, train_dl), accuracy(model, val_dl)
        print(f"Epoch {ep:2d} | kayıp {total_loss / split['train'].sum():.3f} | "
              f"eğitim %{tr_acc*100:.1f} | doğrulama %{va_acc*100:.1f}")
        if va_acc > best:
            best = va_acc
            torch.save(model.state_dict(), "models/lstm_best.pt")

    model.load_state_dict(torch.load("models/lstm_best.pt"))
    print(f"\nEn iyi doğrulama: %{best*100:.1f} | TEST (hiç görülmemiş kişiler): %{accuracy(model, test_dl)*100:.1f}")
    json.dump(classes, open("models/classes.json", "w"))


if __name__ == "__main__":
    main()