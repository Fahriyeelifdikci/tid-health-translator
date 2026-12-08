import os
os.environ["GLOG_minloglevel"] = "2"
import argparse
import glob
import json
import os
import random
import numpy as np
import torch
from data import normalize, resample, load_labels, KP_DIR
from extract_keypoints import extract, VIDEO_DIR
from models import MODELS
from glosses import GLOSS

THRESHOLD = 0.65   # model bundan az eminse "anlaşılamadı" der


def load_model(name="transformer_aug"):
    classes = json.load(open("models/classes.json"))
    model = MODELS[name.split("_")[0]](n_cls=len(classes))
    model.load_state_dict(torch.load(f"models/{name}_best.pt"))
    model.eval()
    return model, classes


def predict_keypoints(model, classes, seq, k=3):
    """(kare, 225) keypoint dizisinden en olası k işareti döndürür."""
    x = torch.from_numpy(resample(normalize(seq)).astype(np.float32))[None]
    with torch.no_grad():
        prob = torch.softmax(model(x), dim=1)[0]
    top = torch.topk(prob, k)
    return [(GLOSS[classes[i]], float(p)) for p, i in zip(top.values, top.indices)]


def predict_video(model, classes, path, k=3):
    seq = extract(path)
    return predict_keypoints(model, classes, seq, k) if seq is not None else []


def test_signers(seed=42):
    """data.py ile aynı mantıkla test setindeki kişileri bulur."""
    names = [os.path.basename(f)[:-4] for f in glob.glob(os.path.join(KP_DIR, "*.npy"))]
    ids = sorted({int(n.split("_")[0].replace("signer", "")) for n in names})
    random.Random(seed).shuffle(ids)
    n_test = max(1, round(len(ids) * 0.13))
    return set(ids[:n_test])


def demo(model, classes, words):
    labels = load_labels()
    to_id = {g: c for c, g in GLOSS.items()}
    tests = test_signers()
    result = []
    for w in words:
        cands = [n for n, l in labels.items()
                 if l == to_id[w] and int(n.split("_")[0].replace("signer", "")) in tests]
        name = random.choice(cands)
        top = predict_video(model, classes, os.path.join(VIDEO_DIR, name + "_color.mp4"))
        g, p = top[0]
        mark = "✓" if g == w else "✗"
        others = ", ".join(f"{a} %{b*100:.0f}" for a, b in top[1:])
        print(f"{w:14s} → {g:14s} %{p*100:3.0f} {mark}   (sonrakiler: {others})   [{name}]")
        result.append(g if p >= THRESHOLD else None)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--words", default="BEBEK,HASTA,DOKTOR,NEREDE")
    args = ap.parse_args()

    model, classes = load_model()
    words = [w.strip().upper() for w in args.words.split(",")]
    print(f"\nTest kişilerinden gerçek videolar seçiliyor: {words}\n")
    glosses = demo(model, classes, words)

    if None in glosses:
        print("\n⚠️ Bazı işaretler anlaşılamadı (güven < %50), tekrar yapılmalı.")
        return
    from llm import gloss_to_sentence
    print(f"\nİşaretler: {' '.join(glosses)}")
    print(f"Cümle    : {gloss_to_sentence(glosses)}")


if __name__ == "__main__":
    main()