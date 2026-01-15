import cv2
import json

face_cascade = cv2.CascadeClassifier(
    "models/haarcascade_frontalface_default.xml"
)

# 改成讀取 FisherFace 模型
model = cv2.face.FisherFaceRecognizer_create()
model.read("fisherface_model.yml")

with open("labels.json", "r", encoding="utf-8") as f:
    label_map = {int(k): v for k, v in json.load(f).items()}

cap = cv2.VideoCapture(0)
THRESHOLD = 5500  # FisherFace 的 confidence 值範圍更大，需要調整 threshold

# 穩定性過濾參數
STABLE_COUNT = 10  # 需要連續出現 10 次才確認
MAX_DISTANCE = 100  # 判斷是否為同一張臉的距離閾值（像素）
MAX_MISSING_FRAMES = 30  # 超過此幀數未出現，則清理該追蹤資料

# 多臉追蹤字典：{track_id: {"center": (cx, cy), "current_name": "...", "candidate_name": "...", "candidate_count": 0, "last_seen": frame_count}}
face_trackers = {}
next_track_id = 0  # 下一個追蹤 ID
frame_count = 0  # 當前幀數計數器

def calculate_distance(point1, point2):
    """計算兩點之間的歐幾里得距離"""
    return ((point1[0] - point2[0]) ** 2 + (point1[1] - point2[1]) ** 2) ** 0.5

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1  # 更新幀數計數器
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.2, minNeighbors=5, minSize=(100, 100)
    )

    # 記錄本幀已匹配的追蹤 ID，避免重複匹配
    matched_track_ids = set()

    for (x, y, w, h) in faces:
        # 計算臉部中心點
        center_x = x + w // 2
        center_y = y + h // 2
        current_center = (center_x, center_y)

        face_img = gray[y:y+h, x:x+w]
        face_img = cv2.resize(face_img, (200, 200))

        label, confidence = model.predict(face_img)

        # 判斷辨識結果
        if confidence < THRESHOLD and label in label_map:
            detected_name = label_map[label]
        else:
            detected_name = "Unknown"

        # 尋找最近的已存在追蹤 ID
        best_track_id = None
        best_distance = float('inf')

        for track_id, tracker in face_trackers.items():
            if track_id in matched_track_ids:
                continue  # 跳過已匹配的追蹤

            distance = calculate_distance(current_center, tracker["center"])
            if distance < best_distance and distance < MAX_DISTANCE:
                best_distance = distance
                best_track_id = track_id

        # 如果找到匹配的追蹤，更新它；否則建立新追蹤
        if best_track_id is not None:
            track_id = best_track_id
            tracker = face_trackers[track_id]
            matched_track_ids.add(track_id)
        else:
            # 建立新的追蹤
            track_id = next_track_id
            next_track_id += 1
            tracker = {
                "center": current_center,
                "current_name": "Unknown",
                "candidate_name": None,
                "candidate_count": 0,
                "last_seen": frame_count
            }
            face_trackers[track_id] = tracker
            matched_track_ids.add(track_id)
            print(f"🆕 建立新追蹤 ID: {track_id}")

        # 更新追蹤資料
        tracker["center"] = current_center
        tracker["last_seen"] = frame_count

        # 🔍 診斷資訊
        print(f"[ID:{track_id}] Label: {label}, Confidence: {confidence:.1f}, Detected: {detected_name}, Display: {tracker['current_name']}, Count: {tracker['candidate_count']}")

        # 穩定性過濾邏輯
        if detected_name == tracker["candidate_name"]:
            # 如果辨識到的名字與候選名字相同，累積次數
            tracker["candidate_count"] += 1

            # 當累積次數達到門檻，更新顯示的名字
            if tracker["candidate_count"] >= STABLE_COUNT:
                if tracker["current_name"] != detected_name:
                    print(f"✅ [ID:{track_id}] 名字確認更新: {tracker['current_name']} -> {detected_name}")
                    tracker["current_name"] = detected_name
                    # 🎯 未來在這裡可以加入觸發其他程式的邏輯
        else:
            # 如果辨識到不同的名字，重新開始計數
            tracker["candidate_name"] = detected_name
            tracker["candidate_count"] = 1

        # 根據目前顯示的名字設定顏色
        if tracker["current_name"] != "Unknown":
            color = (0, 255, 0)  # 綠色 = 認出來
        else:
            color = (0, 0, 255)  # 紅色 = 不認識

        # 繪製框和名字（使用穩定後的 current_name）
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, f"{tracker['current_name']} ({confidence:.1f})",
                    (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    color, 2)

    # 清理長時間未出現的追蹤資料（處理有人離開畫面的情況）
    tracks_to_remove = []
    for track_id, tracker in face_trackers.items():
        if frame_count - tracker["last_seen"] > MAX_MISSING_FRAMES:
            tracks_to_remove.append(track_id)
            print(f"🗑️ 清理追蹤 ID: {track_id}（超過 {MAX_MISSING_FRAMES} 幀未出現）")

    # 清理消失的追蹤
    for track_id in list(face_trackers.keys()):
        if face_trackers[track_id]["last_seen"] < frame_count - MAX_MISSING_FRAMES:
            print(f"🗑️ 清理追蹤 ID: {track_id}（長時間未出現）")
            del face_trackers[track_id]

    cv2.imshow("FisherFace Recognition", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()