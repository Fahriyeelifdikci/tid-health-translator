import glob
import json
import os
import numpy as np
import torch
from data import build_arrays, load_labels, normalize, resample, unknown_class_split, KP_UNK_DIR
from predict import load_model, THRESHOLD


def decisions(model, classes, X):
    with torch.no_grad():
        p = torch.softmax(model(torch.from_numpy(X)), dim=1).numpy()
    pred = np.array([classes[i] for i in p.argmax(1)])
    conf = p.max(1)
    accepted = (conf >= THRESHOLD) & (pred != -1)
    return pred, accepted


def main():
    # Test A: bilinen 50 işaret, test kişileri
    X, y, split, cls50 = build_arrays()
    Xk = X[split["test"]]
    yk = np.array([cls50[i] for i in y[split["test"]]])

    # Test B: modelin hiç görmediği 36 saklı işaret
    labels = load_labels()
    _, hold = unknown_class_split()
    Xh = [resample(normalize(np.load(f)))
          for f in glob.glob(os.path.join(KP_UNK_DIR, "*.npy"))
          if labels.get(os.path.basename(f)[:-4]) in hold]
    Xh = np.stack(Xh).astype(np.float32)
    print(f"\nTest A (bilinen): {len(Xk)} video | Test B (saklı bilinmeyen): {len(Xh)} video | eşik: {THRESHOLD}\n")

    results = {}
    for name in ["transformer_aug", "transformer_aug_unk"]:
        model, classes = load_model(name)
        pk, ak = decisions(model, classes, Xk)
        _, ah = decisions(model, classes, Xh)
        r = {
            "A_dogru_kabul": float((ak & (pk == yk)).mean()),
            "A_yanlis_kabul": float((ak & (pk != yk)).mean()),
            "A_reddedilen": float((~ak).mean()),
            "B_reddedilen": float((~ah).mean()),
            "B_yanlis_kabul": float(ah.mean()),
        }
        results[name] = r
        print(f"{name}")
        print(f"  Test A  ✅ doğru kabul %{r['A_dogru_kabul']*100:.1f} | "
              f"❌ yanlış kabul %{r['A_yanlis_kabul']*100:.1f} | ⏸️ reddedilen %{r['A_reddedilen']*100:.1f}")
        print(f"  Test B  🛡️ reddedilen %{r['B_reddedilen']*100:.1f} | "
              f"❌ yanlışlıkla kabul %{r['B_yanlis_kabul']*100:.1f}\n")

    json.dump(results, open("results/openset.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()