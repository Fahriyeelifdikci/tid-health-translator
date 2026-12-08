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


def risk_coverage(probs, y):
    conf, correct = probs.max(1), probs.argmax(1) == y
    rows = []
    for t in np.arange(0.0, 1.0, 0.05):
        m = conf >= t
        acc = correct[m].mean() if m.any() else float("nan")
        rows.append({"esik": round(float(t), 2), "kapsam": float(m.mean()), "dogruluk": float(acc)})
    return rows


def main():
    X, y, split, classes = build_arrays()
    names = [GLOSS[c] for c in classes]
    model, _ = load_model("transformer_aug")

    p_val, y_val = get_probs(model, X[split["val"]]), y[split["val"]]
    p_test, y_test = get_probs(model, X[split["test"]]), y[split["test"]]

    # 1) Risk–kapsam
    rc_val, rc_test = risk_coverage(p_val, y_val), risk_coverage(p_test, y_test)
    print("\nEşik | Doğrulama: kapsam / doğruluk | Test: kapsam / doğruluk")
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
    plt.scatter([secilen["kapsam"]], [secilen["dogruluk"]], color="red", zorder=5,
                label=f"Seçilen eşik {t:.2f}")
    plt.xlabel("Kapsam (kabul edilen tahmin oranı)")
    plt.ylabel("Kabul edilenlerde doğruluk")
    plt.title("Risk–kapsam eğrisi (Transformer + veri artırma)")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/risk_coverage.png", dpi=150)

    # 2) Confusion matrix (test)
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
    plt.title("Confusion matrix – test seti (satır bazında oran)")
    plt.colorbar(fraction=0.046)
    plt.tight_layout()
    plt.savefig("results/confusion_matrix.png", dpi=150)

    # 3) En çok karışan çiftler (doğrulama + test)
    cm_all = cm.copy()
    for t_, p_ in zip(y_val, p_val.argmax(1)):
        cm_all[t_, p_] += 1
    pairs = [(cm_all[i, j], names[i], names[j]) for i in range(n) for j in range(n) if i != j and cm_all[i, j] > 0]
    pairs.sort(reverse=True)
    print("\nEn çok karışan 10 çift (gerçek → tahmin, adet):")
    for c, a, b in pairs[:10]:
        print(f"  {a:14s} → {b:14s} {c}")

    # 4) En zor işaretler (test)
    per_class = np.diag(cm) / np.maximum(cm.sum(1), 1)
    print("\nTestte en zor 5 işaret:")
    for i in np.argsort(per_class)[:5]:
        print(f"  {names[i]:14s} %{per_class[i]*100:.0f}")

    json.dump({"secilen_esik": t, "risk_coverage_val": rc_val, "risk_coverage_test": rc_test,
               "en_cok_karisan": [(a, b, int(c)) for c, a, b in pairs[:10]]},
              open("results/analysis.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\nGrafikler: results/risk_coverage.png, results/confusion_matrix.png")


if __name__ == "__main__":
    main()