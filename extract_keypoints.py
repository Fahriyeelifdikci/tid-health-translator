import csv
import os
import time
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

VIDEO_DIR = r"C:\tid-veri\autsl\train\train"
LABELS_CSV = r"C:\tid-veri\autsl\train\train_labels.csv"
OUT_DIR = r"C:\tid-veri\autsl\keypoints"
MODEL = "holistic_landmarker.task"

# isaret-listesi.md'deki 48 sağlık/iletişim işareti (AUTSL ClassId)
SELECTED = {52, 58, 82, 83, 96, 95, 210, 72, 108, 192, 211, 1,      # sağlık
            100, 122, 222, 203, 7, 2, 225,                           # durum
            55, 212, 165, 47, 91, 92,                                # zaman
            138, 136, 137, 111,                                      # soru
            65, 86, 186, 146, 29, 196, 151, 164,                     # cevap
            30, 175, 14, 20, 42, 27,                                 # kişi
            94, 217, 200, 112, 172,                                  # ihtiyaç
            204, 220}                                                # var, yok

def to_array(landmarks, n):
    if not landmarks:
        return np.zeros((n, 3), dtype=np.float32)
    if isinstance(landmarks[0], list):
        landmarks = landmarks[0]
    return np.array([[p.x, p.y, p.z] for p in landmarks], dtype=np.float32)


def extract(video_path):
    """Bir videodan (kare, 225) keypoint dizisi çıkarır."""
    options = vision.HolisticLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=MODEL),
        running_mode=vision.RunningMode.VIDEO,
    )
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frames = []
    with vision.HolisticLandmarker.create_from_options(options) as lm:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            r = lm.detect_for_video(image, int(i * 1000 / fps))
            frames.append(np.concatenate([
                to_array(r.pose_landmarks, 33),
                to_array(r.left_hand_landmarks, 21),
                to_array(r.right_hand_landmarks, 21),
            ]).flatten())
            i += 1
    cap.release()
    return np.stack(frames) if frames else None


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # 1) Etiketleri oku, sadece seçili işaretleri al
    samples = []
    with open(LABELS_CSV, encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) < 2 or not row[1].strip().isdigit():
                continue  # başlık satırı vb.
            name, label = row[0].strip(), int(row[1])
            if label in SELECTED:
                samples.append((name, label))
    print(f"Seçili işaretlere ait örnek sayısı: {len(samples)}")

    # 2) Her videoyu işle
    index_path = os.path.join(OUT_DIR, "index.csv")
    done, skipped, missing = 0, 0, 0
    start = time.time()

    with open(index_path, "a", newline="", encoding="utf-8") as idx:
        writer = csv.writer(idx)
        for k, (name, label) in enumerate(samples, 1):
            out_path = os.path.join(OUT_DIR, name + ".npy")
            video_path = os.path.join(VIDEO_DIR, name + "_color.mp4")

            if os.path.exists(out_path):
                skipped += 1
                continue
            if not os.path.exists(video_path):
                missing += 1   # henüz zip'ten çıkmamış olabilir
                continue

            seq = extract(video_path)
            if seq is None:
                missing += 1
                continue
            np.save(out_path, seq)
            writer.writerow([name, label, seq.shape[0]])
            done += 1

            if done % 20 == 0:
                hiz = (time.time() - start) / done
                print(f"[{k}/{len(samples)}] işlenen: {done} | video başı {hiz:.1f} sn")

    print(f"\nBitti. Yeni: {done} | Zaten vardı: {skipped} | Video yok: {missing}")


if __name__ == "__main__":
    main()