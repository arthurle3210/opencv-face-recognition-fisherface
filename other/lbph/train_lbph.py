import cv2
import os
import json
import numpy as np

DATASET_DIR = "dataset"
IMG_SIZE = (200, 200)
MODEL_FILE = "lbph_model.yml"
LABELS_FILE = "labels.json"

faces = []
labels = []
label_map = {}
current_label = 0

# 🔒 用 sorted，確保可重現
for person_name in sorted(os.listdir(DATASET_DIR)):
    person_path = os.path.join(DATASET_DIR, person_name)
    if not os.path.isdir(person_path):
        continue

    label_map[current_label] = person_name

    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)

        img = cv2.imread(img_path)
        if img is None:
            continue

        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        img = cv2.resize(img, IMG_SIZE)

        faces.append(img)
        labels.append(current_label)

    current_label += 1

faces = np.array(faces, dtype="uint8")
labels = np.array(labels)

model = cv2.face.LBPHFaceRecognizer_create(
    radius=1, neighbors=8, grid_x=8, grid_y=8
)
model.train(faces, labels)
model.save(MODEL_FILE)

# ✅ 訓練完直接寫 labels.json
with open(LABELS_FILE, "w", encoding="utf-8") as f:
    json.dump(label_map, f, ensure_ascii=False, indent=2)

print("✅ Training finished")
print("Label map:", label_map)
print(f"Saved: {MODEL_FILE}, {LABELS_FILE}")
