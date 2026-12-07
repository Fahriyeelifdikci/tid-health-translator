import glob
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

VIDEO_DIR = r"C:\tid-veri\autsl\train\train"
MODEL = "holistic_landmarker.task"

# 1) İlk renkli videoyu bul
video_path = sorted(glob.glob(VIDEO_DIR + r"\*_color.mp4"))[0]
print("Video:", video_path)

# 2) Holistic modelini "video" modunda kur
options = vision.HolisticLandmarkerOptions(
    base_options=mp_tasks.BaseOptions(model_asset_path=MODEL),
    running_mode=vision.RunningMode.VIDEO,
)

def to_array(landmarks, n):
    """Noktaları (n, 3) diziye çevirir; bulunamadıysa sıfır döner."""
    if not landmarks:
        return np.zeros((n, 3), dtype=np.float32)
    if isinstance(landmarks[0], list):  # bazı sürümlerde liste içinde liste geliyor
        landmarks = landmarks[0]
    return np.array([[p.x, p.y, p.z] for p in landmarks], dtype=np.float32)

# 3) Videoyu kare kare işle
cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS) or 30
frames = []

with vision.HolisticLandmarker.create_from_options(options) as landmarker:
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)   # OpenCV BGR okur, MediaPipe RGB ister
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect_for_video(image, int(i * 1000 / fps))

        pose = to_array(result.pose_landmarks, 33)
        left = to_array(result.left_hand_landmarks, 21)
        right = to_array(result.right_hand_landmarks, 21)
        frames.append(np.concatenate([pose, left, right]).flatten())  # 75*3 = 225
        i += 1

cap.release()

# 4) Sonuçlar
seq = np.stack(frames)
print("Şekil (kare, sayı):", seq.shape)
print("Sol el bulunamayan kare:", int((seq[:, 99:162] == 0).all(axis=1).sum()))
print("Sağ el bulunamayan kare:", int((seq[:, 162:225] == 0).all(axis=1).sum()))