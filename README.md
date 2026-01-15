# OpenCV Face Recognition - Fisherface

A real-time face recognition system using OpenCV's Fisherface algorithm with multi-face tracking and stability filtering mechanisms.

**[繁體中文版 README](README.zh-TW.md)**

---

## Description

This project implements a complete face recognition pipeline using the Fisherface algorithm (Fisher Linear Discriminant Analysis). It includes tools for collecting face data, training the recognition model, and performing real-time face recognition with advanced tracking capabilities.

## Features

- **Fisherface Algorithm**: Robust face recognition using Fisher Linear Discriminant Analysis
- **Multi-Face Tracking**: Simultaneously track and recognize multiple faces in real-time
- **Stability Filtering**: Requires 10 consecutive confirmations before updating displayed identity
- **Smart Data Collection**: Automatically detects position changes to avoid duplicate images
- **Real-time Recognition**: Live face recognition with confidence scores
- **Customizable Thresholds**: Adjustable recognition confidence thresholds

## Architecture

```mermaid
graph LR
    A[Webcam] --> B[capture_faces.py]
    B --> C[dataset/Person_Name/]
    C --> D[train_fisherface.py]
    D --> E[fisherface_model.yml]
    D --> F[labels.json]
    E --> G[recognize_fisherface.py]
    F --> G
    A --> G
    G --> H[Real-time Recognition]
```

## Workflow

```mermaid
sequenceDiagram
    participant User
    participant Capture as capture_faces.py
    participant Train as train_fisherface.py
    participant Recognize as recognize_fisherface.py

    User->>Capture: Run for each person
    Capture->>Capture: Collect 50 face images
    Capture-->>User: Save to dataset/

    User->>Train: Run once
    Train->>Train: Load all images
    Train->>Train: Train Fisherface model
    Train-->>User: Generate model.yml & labels.json

    User->>Recognize: Run anytime
    Recognize->>Recognize: Load model
    Recognize->>Recognize: Real-time face tracking
    Recognize-->>User: Display recognized names
```

## Requirements

- Python 3.7+
- Webcam
- OpenCV with contrib modules
- NumPy

## Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/YOUR_USERNAME/opencv-face-recognition-fisherface.git
   cd opencv-face-recognition-fisherface
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

   Or install manually:
   ```bash
   pip install opencv-python opencv-contrib-python numpy
   ```

## Usage

### Step 1: Collect Face Data

Run the face capture script for each person you want to recognize:

```bash
python capture_faces.py
```

**Before running:**
- Edit the `PERSON_NAME` variable in [capture_faces.py](capture_faces.py:6) to the person's name
- The script will collect 50 face images and save them to `dataset/{PERSON_NAME}/`
- Move your head to different angles and expressions during capture
- Press `q` to quit early

**Tips:**
- Ensure good lighting conditions
- Face the camera directly
- Move slowly to capture various angles
- Repeat for each person you want to add

### Step 2: Train the Model

After collecting data for all people, train the Fisherface model:

```bash
python train_fisherface.py
```

**Output:**
- `fisherface_model.yml` - Trained Fisherface model
- `labels.json` - Name-to-label mapping

**Note:** You need at least 2 different people in the dataset to train the Fisherface model.

### Step 3: Run Face Recognition

Start the real-time face recognition:

```bash
python recognize_fisherface.py
```

**Features:**
- Green box = Recognized person
- Red box = Unknown person
- Displays confidence score
- Press `q` to quit

## Project Structure

```
opencv-face-recognition-fisherface/
├── capture_faces.py              # Collect face images
├── train_fisherface.py           # Train Fisherface model
├── recognize_fisherface.py       # Real-time face recognition
├── detect_face_webcam.py         # Simple face detection test
├── requirements.txt              # Python dependencies
├── models/
│   └── haarcascade_frontalface_default.xml  # Haar Cascade classifier
├── dataset/                      # Face image dataset (auto-generated)
│   ├── Person1/
│   ├── Person2/
│   └── ...
├── fisherface_model.yml          # Trained model (auto-generated)
└── labels.json                   # Label mapping (auto-generated)
```

## Configuration

### Adjust Recognition Threshold

Edit the `THRESHOLD` value in [recognize_fisherface.py](recognize_fisherface.py:16):

```python
THRESHOLD = 5500  # Lower = stricter, Higher = more lenient
```

- **Lower values**: More strict, fewer false positives
- **Higher values**: More lenient, may recognize more faces but less accurately

### Adjust Capture Count

Edit the `MAX_IMAGES` value in [capture_faces.py](capture_faces.py:8):

```python
MAX_IMAGES = 50  # Number of images to collect per person
```

### Stability Filtering

Edit the `STABLE_COUNT` value in [recognize_fisherface.py](recognize_fisherface.py:19):

```python
STABLE_COUNT = 10  # Number of consecutive confirmations required
```

## Testing Face Detection

Before collecting data, you can test if your webcam and face detection work correctly:

```bash
python detect_face_webcam.py
```

This will show a live feed with face detection boxes.

## Troubleshooting

### Webcam not working
- Check if your webcam is connected and not being used by another application
- Try changing the camera index in `cv2.VideoCapture(0)` to `1` or `2`

### "Cannot load haarcascade xml file"
- Ensure the `models/haarcascade_frontalface_default.xml` file exists
- Download it from [OpenCV's GitHub](https://github.com/opencv/opencv/tree/master/data/haarcascades) if missing

### Low recognition accuracy
- Collect more diverse images (different angles, lighting, expressions)
- Adjust the `THRESHOLD` value
- Ensure good lighting during both training and recognition
- Make sure you have at least 40-50 images per person

### "Not enough samples" error during training
- You need at least 2 different people in the dataset
- Each person should have multiple images

## How It Works

### Fisherface Algorithm

Fisherface (Fisher Linear Discriminant Analysis) is a face recognition algorithm that:
1. Reduces dimensionality while maximizing class separability
2. More robust to lighting variations than Eigenface
3. Works well with smaller datasets
4. Produces a confidence score for each prediction

### Multi-Face Tracking

The recognition system tracks multiple faces by:
1. Calculating face center positions
2. Matching faces across frames based on distance
3. Maintaining separate tracking IDs for each face
4. Cleaning up trackers for faces that leave the frame

### Stability Filtering

To prevent flickering between identities:
1. Each face tracker maintains a candidate identity
2. Identity must be detected consecutively 10 times
3. Only then is the displayed name updated
4. Provides more reliable and stable recognition

---

**Built with OpenCV and Python**
