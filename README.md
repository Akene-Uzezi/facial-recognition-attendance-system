# Facial Recognition Attendance System

A Python prototype for detecting faces from a camera/video stream using OpenCV and InsightFace (buffalo_l model), plus face enrollment and recognition.

## Project structure

```
.
├── README.md
├── commit.sh                 # commit + push helper
├── photo_0.jpeg              # sample photo used by detection tests
├── photo_0.jpg               # sample photo used by detection tests
├── photo_1.jpg               # sample photo used by cam_test_detect.py
├── .gitignore
├── .venv/                    # virtual environment (ignored)
├── data/                     # recognition gallery store (ignored)
│   └── gallery.pkl           # enrolled face embeddings (pickle)
├── enroll_rec/               # enrollment and recognition scripts
│   ├── common.py             # shared InsightFace app + gallery I/O
│   ├── enroll.py             # capture face embeddings via webcam into gallery
│   └── recognise.py          # match faces from webcam or image against gallery
└── learn_tests/
    ├── cam_test.py           # show live camera feed
    ├── cam_test_draw.py      # draw overlay rectangle/text on camera frames
    ├── cam_test_read_vid.py  # read frames from a video file (sprout1.mkv)
    ├── cam_test_save.py      # capture camera frames and save as photo_N.jpg
    ├── cam_test_detect.py    # detect faces and landmarks in photo_1.jpg
    └── detect_vid.py         # detect faces live from the camera
```

## Requirements

- Python 3.8+
- `opencv-python`
- `insightface`
- `numpy`
- `onnxruntime` (installed as insightface dependency)

System dependencies for InsightFace:
- libglib2.0-0
- libsm6
- libxext6
- libxrender-dev
- libgl1-mesa-glx

Dependencies are installed in `.venv`.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install opencv-python insightface numpy
```

## Usage

Activate the virtual environment and run a script:

```bash
source .venv/bin/activate
python learn_tests/cam_test_detect.py
```

Press `q` or `ESC` to quit the camera/video windows where applicable.

### Detection scripts (learn_tests/)

| Script | Description |
| -------- | ------------- |
| `cam_test.py` | Display live camera feed from webcam (device 0) |
| `cam_test_draw.py` | Draw a static rectangle and "Student" label on camera frames |
| `cam_test_read_vid.py` | Read and display `sprout1.mkv`, printing frame count on exit |
| `cam_test_save.py` | Press `s` to save frames as `photo_N.jpg`, `q` to quit |
| `cam_test_detect.py` | Detect faces/landmarks in `photo_1.jpg` using buffalo_l detection; draws bounding boxes, keypoints, and detection scores |
| `detect_vid.py` | Live face detection from the camera with detection score threshold (0.5); draws bounding boxes, keypoints, and scores |

**Notes:**
- `cam_test_detect.py` uses `photo_1.jpg` (not `photo_0.jpg` as previously documented)
- `detect_vid.py` uses a smaller detection size (320x320) for faster real-time performance and filters detections with score < 0.5
- `cam_test_read_vid.py` requires `sprout1.mkv` (gitignored) to exist in the project root

### Enrollment & recognition (enroll_rec/)

| Command | Description |
| ------- | ----------- |
| `python enroll_rec/enroll.py <name>` | Capture up to 8 face embeddings for `<name>` from the webcam (press `space` to capture, `q` to quit). Saved to `data/gallery.pkl`. Requires exactly one face in view per capture. |
| `python enroll_rec/recognise.py` | Live face recognition from the webcam; names are annotated on frames with cosine similarity scores. Press `q` to quit. |
| `python enroll_rec/recognise.py --image <file>` | Recognise faces in an image instead of the webcam. Displays result until `q` or `ESC` is pressed. |

**Recognition details:**
- Uses cosine similarity threshold of **0.4** (configurable via `THRESHOLD` in `recognise.py`)
- Matches against all stored embeddings per person; uses max similarity across embeddings
- Shows "unknown" in red for scores below threshold, known names in green

## Configuration

Key parameters you may want to adjust:

| File | Parameter | Default | Description |
|------|-----------|---------|-------------|
| `enroll_rec/common.py` | `det_size` | (640, 640) | Detection input size for enrollment/recognition |
| `enroll_rec/enroll.py` | `TARGET` | 8 | Number of embeddings to capture per person |
| `enroll_rec/recognise.py` | `THRESHOLD` | 0.4 | Cosine similarity threshold for recognition |
| `learn_tests/detect_vid.py` | `det_size` | (320, 320) | Detection input size for live detection |
| `learn_tests/detect_vid.py` | score filter | 0.5 | Minimum detection score to display |

## Notes

- InsightFace uses the `buffalo_l` detection model on `CPUExecutionProvider`.
- Enrollment requires exactly one face in view per capture (validated in code).
- `recognise.py` requires a non-empty gallery; run `enroll.py` first.
- `data/`, `photo_*.jpg`, `sprout1.mkv`, `commit.sh`, `run.sh`, and `enroll_rec/*_` are gitignored.
- The gallery is stored as a pickle file mapping names to lists of normalized embeddings.

## Troubleshooting

**InsightFace model download fails:**
- The first run downloads the `buffalo_l` model (~140MB) to `~/.insightface/models/buffalo_l/`
- Ensure internet access or pre-download the model

**Camera not found:**
- Check `cv2.VideoCapture(0)` - try different indices (0, 1, 2...) for multiple cameras
- Ensure camera permissions are granted

**Poor recognition accuracy:**
- Increase `TARGET` in `enroll.py` to capture more embeddings per person
- Adjust `THRESHOLD` in `recognise.py` (lower = more permissive, higher = stricter)
- Ensure good lighting and frontal face during enrollment