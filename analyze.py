import argparse
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from data import build_arrays
from glosses import GLOSS
from predict import load_model


def get_probs(model, X):
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 256):
            out.append(torch.softmax(model(torch.from_numpy(X[i:i + 256])), dim=1).numpy())
    return np.concatenate(out)


def risk_coverage(probs, y, unk_idx=None):
    """Kabul = güven >= eşik VE tahmin 'bilinmeyen' değil."""
    conf, pred = probs.max(1), probs.argmax(1)
    correct = pred == y
    not_unk = pred != unk_idx if unk_idx is not None else np.ones_like(correct)
    rows = []
    for t in np.arange(0.0, 1.0, 0.05):
        m = (conf >= t) & not_unk
        acc = correct[m].mean() if m.any() else float("nan")
        rows.append({"esik": round(float(t), 2), "kapsam": float(m.mean()), "dogruluk": float(acc)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="transformer_aug_unk")
    args = ap.parse_args()

    use_unk = "_unk" in args.model
    X, y, split, classes = build_arrays(unknown=use_unk)
    names = [GLOSS[c] for c in classes]
    unk_idx = classes.index(-1) if -1 in classes else None
    model, _ = load_model(args.model)

    # Eşik seçimi sadece bilinen işaretler üzerinde
    known = y != unk_idx if unk_idx is not None else np.ones(len(y), bool)
    vmask, tmask = split["val"] & known, split["test"] & known
    p_val, y_val = get_probs(model, X[vmask]), y[vmask]
    p_test, y_test = get_probs(model, X[tmask]), y[tmask]

    rc_val, rc_test = risk_coverage(p_val, y_val, unk_idx), risk_coverage(p_test, y_test, unk_idx)
    print(f"\nModel: {args.model}")
    print("Eşik | Doğrulama: kapsam / doğruluk | Test: kapsam / doğruluk")
    for a, b in zip(rc_val, rc_test):
        print(f" {a['esik']:.2f} |      %{a['kapsam']*100:5.1f} / %{a['dogruluk']*100:5.1f}       |"
              f"  %{b['kapsam']*100:5.1f} / %{b['dogruluk']*100:5.1f}")

    hedef = 0.90
    secilen = next((r for r in rc_val if r["dogruluk"] >= hedef), rc_val[-1])
    t = secilen["esik"]
    test_row = next(r for r in rc_test if r["esik"] == t)
    print(f"\n→ Doğrulamada %{hedef*100:.0f} doğruluk için seçilen eşik: {t:.2f}")
    print(f"  Doğrulama: kapsam %{secilen['kapsam']*100:.1f}, doğruluk %{secilen['dogruluk']*100:.1f}")
    print(f"  Test     : kapsam %{test_row['kapsam']*100:.1f}, doğruluk %{test_row['dogruluk']*100:.1f}")

    plt.figure(figsize=(6, 4.5))
    for rc, lab in [(rc_val, "Doğrulama"), (rc_test, "Test")]:
        plt.plot([r["kapsam"] for r in rc], [r["dogruluk"] for r in rc], marker="o", ms=3, label=lab)
    plt.scatter([secilen["kapsam"]], [secilen["dogruluk"]], color="red", zorder=5, label=f"Seçilen eşik {t:.2f}")
    plt.xlabel("Kapsam (kabul edilen tahmin oranı)")
    plt.ylabel("Kabul edilenlerde doğruluk")
    plt.title(f"Risk–kapsam eğrisi ({args.model})")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"results/risk_coverage_{args.model}.png", dpi=150)

    # Confusion matrix (test, bilinen işaretler)
    n = len(classes)
    cm = np.zeros((n, n), dtype=int)
    for t_, p_ in zip(y_test, p_test.argmax(1)):
        cm[t_, p_] += 1
    cm_norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    plt.figure(figsize=(13, 12))
    plt.imshow(cm_norm, cmap="Blues")
    plt.xticks(range(n), names, rotation=90, fontsize=7)
    plt.yticks(range(n), names, fontsize=7)
    plt.xlabel("Tahmin")
    plt.ylabel("Gerçek")
    plt.title(f"Confusion matrix – test ({args.model})")
    plt.colorbar(fraction=0.046)
    plt.tight_layout()
    plt.savefig(f"results/confusion_matrix_{args.model}.png", dpi=150)

    pairs = [(cm[i, j], names[i], names[j]) for i in range(n) for j in range(n) if i != j and cm[i, j] > 0]
    pairs.sort(reverse=True)
    print("\nTestte en çok karışan 10 çift (gerçek → tahmin, adet):")
    for c, a, b in pairs[:10]:
        print(f"  {a:14s} → {b:14s} {c}")

    json.dump({"model": args.model, "secilen_esik": t, "risk_coverage_val": rc_val,
               "risk_coverage_test": rc_test, "en_cok_karisan": [(a, b, int(c)) for c, a, b in pairs[:10]]},
              open(f"results/analysis_{args.model}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()