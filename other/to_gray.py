import cv2
import glob
import os

# 取得目前這個 py 檔所在的資料夾
base_dir = os.path.dirname(os.path.abspath(__file__))

# 找出所有 png 圖片
image_paths = glob.glob(os.path.join(base_dir, "*.jpg"))

print(f"Found {len(image_paths)} images")

for img_path in image_paths:
    img = cv2.imread(img_path)

    if img is None:
        print(f"Skip (cannot read): {img_path}")
        continue

    # BGR → Gray
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Gray → 3 channel (BGR)
    gray_3ch = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    # 覆蓋存回原檔
    cv2.imwrite(img_path, gray_3ch)

print("Done! All images converted to grayscale (3-channel).")
