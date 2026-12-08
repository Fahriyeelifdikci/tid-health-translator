import os
import random
import time
import numpy as np
from extract_keypoints import extract, VIDEO_DIR
from data import load_labels, unknown_class_split, KP_UNK_DIR

PER_CLASS = 4


def main():
    os.makedirs(KP_UNK_DIR, exist_ok=True)
    labels = load_labels()
    unk_train, unk_hold = unknown_class_split()
    print(f"Eğitimde 'bilinmeyen': {len(unk_train)} işaret | Saklı (test): {len(unk_hold)} işaret")

    by_class = {}
    for name, lab in labels.items():
        if lab in unk_train or lab in unk_hold:
            by_class.setdefault(lab, []).append(name)

    rng = random.Random(0)
    todo = []
    for lab in sorted(by_class):
        names = sorted(by_class[lab])
        rng.shuffle(names)
        todo += names[:PER_CLASS]
    print(f"İşlenecek video: {len(todo)}")

    done, start = 0, time.time()
    for k, name in enumerate(todo, 1):
        out = os.path.join(KP_UNK_DIR, name + ".npy")
        if os.path.exists(out):
            continue
        seq = extract(os.path.join(VIDEO_DIR, name + "_color.mp4"))
        if seq is not None:
            np.save(out, seq)
            done += 1
        if done and done % 25 == 0:
            print(f"[{k}/{len(todo)}] video başı {(time.time() - start) / done:.1f} sn")
    print(f"\nBitti. Yeni: {done}")


if __name__ == "__main__":
    main()