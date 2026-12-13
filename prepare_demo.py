import glob
import os
import random
import shutil
import numpy as np
from data import load_labels, unknown_class_split, KP_DIR, KP_UNK_DIR
from predict import load_model, predict_keypoints, test_signers, THRESHOLD
from extract_keypoints import VIDEO_DIR
from glosses import GLOSS

DEMO_DIR = r"C:\tid-veri\demo"
SENTENCES = [
    ["BEBEK", "HASTA", "DOKTOR", "NEREDE"],
    ["BEN", "İLAÇ", "YOK"],
    ["ANNE", "KAZA", "HASTANE", "YARDIM"],
]


def signer_of(name):
    return int(name.split("_")[0].replace("signer", ""))


def copy_video(name, new_name):
    shutil.copy(os.path.join(VIDEO_DIR, name + "_color.mp4"), os.path.join(DEMO_DIR, new_name))


def main():
    os.makedirs(DEMO_DIR, exist_ok=True)
    model, classes = load_model()
    labels = load_labels()
    to_id = {g: c for c, g in GLOSS.items()}
    tests = test_signers()
    rng = random.Random(1)

    # 1) Cümleler: her kelime için doğru ve emin tanınan bir test videosu
    for si, words in enumerate(SENTENCES, 1):
        print(f"\nCümle {si}: {' '.join(words)}")
        for wi, w in enumerate(words, 1):
            cands = [n for n, l in labels.items() if l == to_id[w] and signer_of(n) in tests]
            rng.shuffle(cands)
            chosen = None
            for n in cands:
                f = os.path.join(KP_DIR, n + ".npy")
                if not os.path.exists(f):
                    continue
                g, p = predict_keypoints(model, classes, np.load(f))[0]
                if g == w and p >= THRESHOLD:
                    chosen = (n, p)
                    break
            if chosen is None:
                print(f"  ! {w}: uygun video bulunamadı")
                continue
            n, p = chosen
            copy_video(n, f"cumle{si}_{wi}_{w}.mp4")
            print(f"  {wi}. {w:10s} ← {n}  (%{p*100:.0f})")

    # 2) Ekstra: modelin hiç görmediği bir işaret → BİLİNMEYEN demeli
    _, hold = unknown_class_split()
    print("\nEkstra örnekler:")
    for f in sorted(glob.glob(os.path.join(KP_UNK_DIR, "*.npy"))):
        n = os.path.basename(f)[:-4]
        if labels.get(n) in hold:
            g, p = predict_keypoints(model, classes, np.load(f))[0]
            if g == "BİLİNMEYEN":
                copy_video(n, f"ekstra_bilinmeyen_{labels[n]}.mp4")
                print(f"  🛡️ bilinmeyen ← {n} (AUTSL no {labels[n]}, model: BİLİNMEYEN %{p*100:.0f})")
                break

    # 3) Ekstra: model emin değil ama doğru cevap ilk 3'te → seçenek butonları çıkmalı
    test_files = [f for f in glob.glob(os.path.join(KP_DIR, "*.npy"))
                  if signer_of(os.path.basename(f)) in tests]
    rng.shuffle(test_files)
    for f in test_files:
        n = os.path.basename(f)[:-4]
        true_w = GLOSS.get(labels.get(n))
        top = predict_keypoints(model, classes, np.load(f))
        if top[0][1] < THRESHOLD and top[0][0] != "BİLİNMEYEN" and true_w in [g for g, _ in top]:
            copy_video(n, f"ekstra_kararsiz_{true_w}.mp4")
            opts = ", ".join(f"{g} %{p*100:.0f}" for g, p in top)
            print(f"  🤔 kararsız ← {n} (gerçek: {true_w} | model: {opts})")
            break

    print(f"\nVideolar: {DEMO_DIR}")


if __name__ == "__main__":
    main()