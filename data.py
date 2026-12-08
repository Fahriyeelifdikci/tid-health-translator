import glob
import os
import random
import numpy as np

KP_DIR = r"C:\tid-veri\autsl\keypoints"
KP_UNK_DIR = r"C:\tid-veri\autsl\keypoints_unknown"
LABELS_CSV = r"C:\tid-veri\autsl\train\train_labels.csv"
T = 48          # her video 48 kareye örneklenecek
UNKNOWN = -1    # "bilinmeyen" sınıfının etiketi


def load_labels():
    labels = {}
    with open(LABELS_CSV, encoding="utf-8") as f:
        for line in f:
            p = line.strip().split(",")
            if len(p) >= 2 and p[1].strip().isdigit():
                labels[p[0].strip()] = int(p[1])
    return labels


def unknown_class_split(n_holdout=36, seed=0):
    """Kullanmadığımız 176 işareti: (eğitimde 'bilinmeyen' olacaklar, testte saklananlar)."""
    from glosses import GLOSS
    others = sorted(set(range(226)) - set(GLOSS))
    random.Random(seed).shuffle(others)
    return set(others[n_holdout:]), set(others[:n_holdout])


def normalize(seq):
    """Omuz ortası = merkez, omuz genişliği = 1 birim."""
    x = seq.reshape(-1, 75, 3).copy()
    ls, rs = x[:, 11, :2], x[:, 12, :2]           # MediaPipe pose: 11 sol omuz, 12 sağ omuz
    center = (ls + rs) / 2
    width = np.linalg.norm(ls - rs, axis=1, keepdims=True)
    width[width < 1e-6] = 1.0
    found = (x[:, :, :2] != 0).any(axis=2, keepdims=True)   # bulunamayan (sıfır) noktalar sıfır kalsın
    x[:, :, :2] = np.where(found, (x[:, :, :2] - center[:, None, :]) / width[:, None, :], 0)
    return x.reshape(-1, 225)


def resample(seq, t=T):
    """Videodan eşit aralıklı t kare seçer."""
    idx = np.round(np.linspace(0, len(seq) - 1, t)).astype(int)
    return seq[idx]


def build_arrays(seed=42, unknown=False):
    labels = load_labels()
    files = [(f, False) for f in glob.glob(os.path.join(KP_DIR, "*.npy"))]
    if unknown:
        unk_train, _ = unknown_class_split()
        files += [(f, True) for f in glob.glob(os.path.join(KP_UNK_DIR, "*.npy"))]

    X, y, signers = [], [], []
    for f, is_unk in files:
        name = os.path.splitext(os.path.basename(f))[0]
        if name not in labels:
            continue
        lab = labels[name]
        if is_unk:
            if lab not in unk_train:
                continue          # saklı işaretler eğitime girmez
            lab = UNKNOWN
        seq = np.load(f)
        X.append(resample(normalize(seq)))
        y.append(lab)
        signers.append(int(name.split("_")[0].replace("signer", "")))

    X = np.stack(X).astype(np.float32)
    classes = sorted(set(y))
    to_idx = {c: i for i, c in enumerate(classes)}   # AUTSL no → 0..N-1
    y = np.array([to_idx[c] for c in y])
    signers = np.array(signers)

    # Kişiye göre bölme
    ids = sorted(set(signers))
    random.Random(seed).shuffle(ids)
    n_test = max(1, round(len(ids) * 0.13))
    test_ids, val_ids = set(ids[:n_test]), set(ids[n_test:2 * n_test])
    split = {
        "train": ~np.isin(signers, list(test_ids | val_ids)),
        "val": np.isin(signers, list(val_ids)),
        "test": np.isin(signers, list(test_ids)),
    }
    print(f"Toplam örnek: {len(X)} | sınıf: {len(classes)} | kişi: {len(ids)}")
    for k, m in split.items():
        print(f"  {k}: {m.sum()} örnek")
    return X, y, split, classes