import cv2
import os
import time
import numpy as np

PERSON_NAME = "Input"
SAVE_DIR = f"dataset/{PERSON_NAME}"
MAX_IMAGES = 50

os.makedirs(SAVE_DIR, exist_ok=True)

face_cascade = cv2.CascadeClassifier(
    "models/haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(0)
count = 0
last_capture_time = 0
last_face_position = None
CAPTURE_INTERVAL = 0.3  # 最少間隔
POSITION_THRESHOLD = 30  # 人臉位置要移動至少30像素

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.2, minNeighbors=5, minSize=(100, 100)
    )

    current_time = time.time()
    
    for (x, y, w, h) in faces:
        # 檢查時間間隔是否足夠
        if current_time - last_capture_time < CAPTURE_INTERVAL:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
            continue
        
        # 檢查人臉位置是否有顯著變化
        should_capture = False
        
        if last_face_position is None:
            should_capture = True
        else:
            # 計算位置變化
            last_x, last_y, last_w, last_h = last_face_position
            position_change = abs(x - last_x) + abs(y - last_y)
            size_change = abs(w - last_w) + abs(h - last_h)
            
            # 如果位置或大小變化足夠大，就拍
            if position_change > POSITION_THRESHOLD or size_change > 20:
                should_capture = True
        
        # 拍照
        if should_capture:
            face_img = gray[y:y+h, x:x+w]
            face_img = cv2.resize(face_img, (200, 200))

            file_path = f"{SAVE_DIR}/{count}.jpg"
            cv2.imwrite(file_path, face_img)
            count += 1
            last_capture_time = current_time
            last_face_position = (x, y, w, h)
            
            print(f"✅ Captured: {count}/{MAX_IMAGES}")
        
        # 繪製邊框
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
        cv2.putText(frame, f"{count}/{MAX_IMAGES}",
                    (x, y-10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0,255,0), 2)

    cv2.imshow("Capture Faces", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    if count >= MAX_IMAGES:
        break

cap.release()
cv2.destroyAllWindows()
print(f"✅ Face capture finished: {count} images saved")