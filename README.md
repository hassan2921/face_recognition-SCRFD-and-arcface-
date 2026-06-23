# Hawk Vision — Face Recognition Module

**Detection:** SCRFD (Sample and Computation Redistribution Face Detector)  
**Recognition:** ArcFace (Additive Angular Margin Loss embeddings)  
**Runtime:** InsightFace + ONNX Runtime

---

## File Structure

```
hawk_vision/
├── main.py            ← CLI entry point (build DB, run camera, test image)
├── pipeline.py        ← Orchestrates the full SCRFD + ArcFace pipeline
├── detector.py        ← SCRFD face detection wrapper
├── recogniser.py      ← ArcFace embedding + database lookup
├── database.py        ← Embedding database (build, save, load, match)
├── model_loader.py    ← Loads InsightFace models once (ONNX sessions)
├── visualiser.py      ← Draws boxes, labels, landmarks on frames
├── camera.py          ← Live camera / RTSP stream loop
├── models.py          ← FaceResult and FrameResult dataclasses
├── config.py          ← All tuneable settings in one place
├── requirements.txt   ← Python dependencies
└── registered_faces/  ← (you create this)
    ├── Ali_Fayyaz/
    │   ├── photo1.jpg
    │   └── photo2.jpg
    └── Hassan/
        └── photo1.jpg
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Add registered face images
```
registered_faces/
    Person_Name/
        img1.jpg
        img2.jpg   ← more images = better accuracy
```

### 3. Build the embedding database
```bash
python main.py --build-db
```

### 4. Run live recognition
```bash
python main.py --camera               # default camera (index 0)
python main.py --camera --source 1    # second camera
python main.py --camera --source rtsp://192.168.1.10/stream   # IP camera
```

### 5. Test on a single image
```bash
python main.py --image test.jpg
# Saves result_test.jpg with annotated boxes
```

### 6. List registered identities
```bash
python main.py --list
```

---

## Using as a Python Module

```python
from pipeline import FaceRecognitionPipeline
import cv2

pipe = FaceRecognitionPipeline()

# Build DB once
pipe.build_database()

# Process a frame
frame = cv2.imread("frame.jpg")
result = pipe.process_frame(frame, frame_id=42)

print(result.has_unknown)    # True/False → feeds Danger Scoring Engine
print(result.known_names)    # ["Ali_Fayyaz"]
print(result.to_dict())      # JSON-ready dict → RESTful Alert API

# Register a new person at runtime
pipe.register_person("New_Person", "new_person.jpg")
```

---

## Integration with Hawk Vision Pipeline

`process_frame()` returns a `FrameResult` with a `.to_dict()` method:

```json
{
  "frame_id": 42,
  "face_count": 2,
  "has_unknown": true,
  "unknown_count": 1,
  "known_names": ["Ali_Fayyaz"],
  "faces": [
    {
      "identity": "Ali_Fayyaz",
      "is_known": true,
      "similarity": 0.812,
      "det_score": 0.97,
      "bbox": [120, 80, 250, 240],
      "landmarks": [[...], ...]
    }
  ]
}
```

Feed `has_unknown` and `face_count` into the **Danger Scoring Engine**  
Send `to_dict()` via the **RESTful Alert API** to the **React Dashboard**

---

## Configuration (`config.py`)

| Setting | Default | Description |
|---|---|---|
| `MODEL_PACK` | `buffalo_l` | `buffalo_l` = high accuracy, `buffalo_s` = lightweight |
| `SIMILARITY_THRESHOLD` | `0.45` | Raise to reduce false matches |
| `DET_SIZE` | `(640, 640)` | SCRFD input resolution |
| `GPU_ID` | `-1` | `-1` = CPU, `0` = first CUDA GPU |
| `FRAME_SKIP` | `1` | Process every N-th frame |
| `REGISTERED_FACES_DIR` | `registered_faces` | Folder with face images |
| `DB_PATH` | `face_db.pkl` | Embedding database file |

---

