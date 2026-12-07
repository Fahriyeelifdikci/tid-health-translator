import argparse
import json
import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from data import build_arrays
from models import MODELS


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
    ap.add_argument("--model", choices=MODELS.keys(), default="lstm")
    ap.add_argument("--epochs", type=int, default=40)
    args = ap.parse_args()
    torch.manual_seed(42)

    X, y, split, classes = build_arrays()
    def loader(k, shuffle):
        ds = TensorDataset(torch.from_numpy(X[split[k]]), torch.from_numpy(y[split[k]]).long())
        return DataLoader(ds, batch_size=64, shuffle=shuffle)
    train_dl, val_dl, test_dl = loader("train", True), loader("val", False), loader("test", False)

    model = MODELS[args.model](n_cls=len(classes))
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {args.model} | parametre sayısı: {n_params:,}")

    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    ckpt = f"models/{args.model}_best.pt"
    best, history, start = 0.0, [], time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in train_dl:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(yb)
        tr, va = accuracy(model, train_dl), accuracy(model, val_dl)
        loss_avg = total_loss / split["train"].sum()
        history.append({"epoch": ep, "loss": loss_avg, "train": tr, "val": va})
        print(f"Epoch {ep:2d} | kayıp {loss_avg:.3f} | eğitim %{tr*100:.1f} | doğrulama %{va*100:.1f}")
        if va > best:
            best = va
            torch.save(model.state_dict(), ckpt)

    model.load_state_dict(torch.load(ckpt))
    test = accuracy(model, test_dl)
    minutes = (time.time() - start) / 60
    print(f"\nEn iyi doğrulama: %{best*100:.1f} | TEST: %{test*100:.1f} | süre: {minutes:.1f} dk")

    json.dump(classes, open("models/classes.json", "w"))
    json.dump({"model": args.model, "params": n_params, "best_val": best, "test": test,
               "minutes": minutes, "n_train": int(split["train"].sum()), "history": history},
              open(f"results/{args.model}.json", "w"), indent=2)


if __name__ == "__main__":
    main()