# Facial Recognition Attendance System

A Python prototype for detecting faces from a camera/video stream using OpenCV and InsightFace (buffalo_l model), plus face enrollment and recognition.

## Project structure

```
.
├── README.md
├── commit.sh                 # commit + push helper
├── photo_0.jpeg              # sample photo used by detection tests
├── photo_0.jpg               # sample photo used by detection tests
├── photo_1.jpg               # sample photo used by detection tests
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
    ├── cam_test_detect.py    # detect faces and landmarks in photo_0.jpg
    └── detect_vid.py         # detect faces live from the camera
```

## Requirements

- Python 3
- `opencv-python`
- `insightface`
- `numpy`

Dependencies are installed in `.venv`.

## Usage

Activate the virtual environment and run a script:

```bash
source .venv/bin/activate
python learn_tests/cam_test_detect.py
```

Press `q` to quit the camera/video windows where applicable.

### Detection scripts

| Script | Description |
| -------- | ------------- |
| `cam_test.py` | Display live camera feed |
| `cam_test_draw.py` | Draw a rectangle and label on camera frames |
| `cam_test_read_vid.py` | Read and display `sprout1.mkv`, printing frame count |
| `cam_test_save.py` | Press `s` to save frames as `photo_N.jpg`, `q` to quit |
| `cam_test_detect.py` | Detect faces/landmarks in `photo_0.jpg` and show detections |
| `detect_vid.py` | Live face detection from the camera |

### Enrollment & recognition

| Command | Description |
| ------- | ----------- |
| `python enroll_rec/enroll.py <name>` | Capture up to 8 face embeddings for `<name>` from the webcam (press space to capture, `q` to quit). Saved to `data/gallery.pkl`. |
| `python enroll_rec/recognise.py` | Live face recognition from the webcam; names are annotated on frames. Press `q` to quit. |
| `python enroll_rec/recognise.py --image <file>` | Recognise faces in an image instead of the webcam. |

## Notes

- InsightFace uses the `buffalo_l` detection model on `CPUExecutionProvider`.
- Enrollment requires exactly one face in view per capture.
- `recognise.py` requires a non-empty gallery; run `enroll.py` first.
- `data/`, `photo_*.jpg`, `run.sh`, and `commit.sh` are gitignored.
