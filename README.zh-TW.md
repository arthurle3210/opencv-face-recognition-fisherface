# OpenCV 人臉辨識 - Fisherface

基於 OpenCV Fisherface 演算法的即時人臉辨識系統，具備多人臉追蹤與穩定性過濾機制。

**[English README](README.md)**

---

## 專案簡介

本專案使用 Fisherface 演算法（Fisher 線性判別分析）實作完整的人臉辨識流程，包含人臉資料收集、模型訓練、以及具備進階追蹤功能的即時人臉辨識工具。

## 功能特色

- **Fisherface 演算法**：使用 Fisher 線性判別分析進行強健的人臉辨識
- **多人臉追蹤**：同時追蹤並辨識多個人臉
- **穩定性過濾**：需連續確認 10 次才更新顯示的身分
- **智慧資料收集**：自動偵測位置變化，避免收集重複影像
- **即時辨識**：即時人臉辨識並顯示信心分數
- **可調整閾值**：可自訂辨識信心閾值

## 系統架構

```mermaid
graph LR
    A[網路攝影機] --> B[capture_faces.py]
    B --> C[dataset/人名/]
    C --> D[train_fisherface.py]
    D --> E[fisherface_model.yml]
    D --> F[labels.json]
    E --> G[recognize_fisherface.py]
    F --> G
    A --> G
    G --> H[即時辨識]
```

## 工作流程

```mermaid
sequenceDiagram
    participant User as 使用者
    participant Capture as capture_faces.py
    participant Train as train_fisherface.py
    participant Recognize as recognize_fisherface.py

    User->>Capture: 為每個人執行
    Capture->>Capture: 收集 50 張人臉影像
    Capture-->>User: 儲存至 dataset/

    User->>Train: 執行一次
    Train->>Train: 載入所有影像
    Train->>Train: 訓練 Fisherface 模型
    Train-->>User: 產生 model.yml & labels.json

    User->>Recognize: 隨時執行
    Recognize->>Recognize: 載入模型
    Recognize->>Recognize: 即時人臉追蹤
    Recognize-->>User: 顯示辨識結果
```

## 系統需求

- Python 3.7+
- 網路攝影機
- OpenCV（含 contrib 模組）
- NumPy

## 安裝步驟

1. **複製專案**
   ```bash
   git clone https://github.com/YOUR_USERNAME/opencv-face-recognition-fisherface.git
   cd opencv-face-recognition-fisherface
   ```

2. **安裝相依套件**
   ```bash
   pip install -r requirements.txt
   ```

   或手動安裝：
   ```bash
   pip install opencv-python opencv-contrib-python numpy
   ```

## 使用說明

### 步驟 1：收集人臉資料

為每個要辨識的人執行人臉擷取程式：

```bash
python capture_faces.py
```

**執行前：**
- 編輯 [capture_faces.py](capture_faces.py:6) 中的 `PERSON_NAME` 變數為該人的名字
- 程式會收集 50 張人臉影像並儲存至 `dataset/{人名}/`
- 擷取過程中請移動頭部以拍攝不同角度與表情
- 按 `q` 可提前結束

**提示：**
- 確保光線充足
- 正面面對攝影機
- 緩慢移動以擷取各種角度
- 為每個要加入的人重複此步驟

### 步驟 2：訓練模型

收集完所有人的資料後，訓練 Fisherface 模型：

```bash
python train_fisherface.py
```

**輸出檔案：**
- `fisherface_model.yml` - 訓練好的 Fisherface 模型
- `labels.json` - 名字與標籤的對應表

**注意：** 訓練 Fisherface 模型至少需要 2 個不同的人在資料集中。

### 步驟 3：執行人臉辨識

啟動即時人臉辨識：

```bash
python recognize_fisherface.py
```

**功能說明：**
- 綠色框 = 已辨識的人
- 紅色框 = 未知的人
- 顯示信心分數
- 按 `q` 結束程式

## 專案結構

```
opencv-face-recognition-fisherface/
├── capture_faces.py              # 收集人臉影像
├── train_fisherface.py           # 訓練 Fisherface 模型
├── recognize_fisherface.py       # 即時人臉辨識
├── detect_face_webcam.py         # 簡易人臉偵測測試
├── requirements.txt              # Python 相依套件
├── models/
│   └── haarcascade_frontalface_default.xml  # Haar Cascade 分類器
├── dataset/                      # 人臉影像資料集（自動產生）
│   ├── Person1/
│   ├── Person2/
│   └── ...
├── fisherface_model.yml          # 訓練好的模型（自動產生）
└── labels.json                   # 標籤對應表（自動產生）
```

## 參數調整

### 調整辨識閾值

編輯 [recognize_fisherface.py](recognize_fisherface.py:16) 中的 `THRESHOLD` 值：

```python
THRESHOLD = 5500  # 越低 = 越嚴格，越高 = 越寬鬆
```

- **較低的值**：更嚴格，較少誤判
- **較高的值**：更寬鬆，可能辨識更多人臉但準確度較低

### 調整擷取數量

編輯 [capture_faces.py](capture_faces.py:8) 中的 `MAX_IMAGES` 值：

```python
MAX_IMAGES = 50  # 每人要收集的影像數量
```

### 穩定性過濾

編輯 [recognize_fisherface.py](recognize_fisherface.py:19) 中的 `STABLE_COUNT` 值：

```python
STABLE_COUNT = 10  # 需要連續確認的次數
```

## 測試人臉偵測

在收集資料前，您可以先測試攝影機和人臉偵測是否正常運作：

```bash
python detect_face_webcam.py
```

這會顯示即時影像並標記偵測到的人臉。

## 常見問題

### 攝影機無法啟動
- 檢查攝影機是否已連接且未被其他應用程式使用
- 嘗試將 `cv2.VideoCapture(0)` 中的 `0` 改為 `1` 或 `2`

### 「Cannot load haarcascade xml file」錯誤
- 確認 `models/haarcascade_frontalface_default.xml` 檔案存在
- 如果遺失，可從 [OpenCV GitHub](https://github.com/opencv/opencv/tree/master/data/haarcascades) 下載

### 辨識準確度不佳
- 收集更多樣化的影像（不同角度、光線、表情）
- 調整 `THRESHOLD` 值
- 確保訓練和辨識時都有良好的光線
- 確保每人至少有 40-50 張影像

### 訓練時出現「樣本不足」錯誤
- 資料集中至少需要 2 個不同的人
- 每個人都應該有多張影像

## 運作原理

### Fisherface 演算法

Fisherface（Fisher 線性判別分析）是一種人臉辨識演算法，具備以下特性：
1. 在降低維度的同時最大化類別可分性
2. 相較於 Eigenface，對光線變化更為強健
3. 在較小資料集上也能有良好表現
4. 為每次預測提供信心分數

### 多人臉追蹤

辨識系統透過以下方式追蹤多個人臉：
1. 計算人臉中心位置
2. 根據距離匹配跨幀的人臉
3. 為每個人臉維護獨立的追蹤 ID
4. 清理已離開畫面的人臉追蹤資料

### 穩定性過濾

為了防止身分在不同人之間閃爍：
1. 每個人臉追蹤器維護一個候選身分
2. 身分必須連續被偵測到 10 次
3. 只有在達到閾值後才更新顯示的名字
4. 提供更可靠和穩定的辨識結果

---

**使用 OpenCV 與 Python 建構**
