# Facial Recognition Attendance System

A Python prototype for detecting faces from a camera/video stream using OpenCV and InsightFace (buffalo_l model).

## Project structure

```
.
├── README.md
├── commit.sh                 # commit + push helper
├── photo_0.jpg               # sample photo used by detection tests
├── .gitignore
├── .venv/                    # virtual environment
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

Dependencies are installed in `.venv`.

## Usage

Activate the virtual environment and run a script:

```bash
source .venv/bin/activate
python learn_tests/cam_test_detect.py
```

Press `q` to quit the camera/video windows where applicable.

### Scripts

| Script | Description |
| -------- | ------------- |
| `cam_test.py` | Display live camera feed |
| `cam_test_draw.py` | Draw a rectangle and label on camera frames |
| `cam_test_read_vid.py` | Read and display `sprout1.mkv`, printing frame count |
| `cam_test_save.py` | Press `s` to save frames as `photo_N.jpg`, `q` to quit |
| `cam_test_detect.py` | Detect faces/landmarks in `photo_0.jpg` and show detections |
| `detect_vid.py` | Live face detection from the camera |

## Notes

- InsightFace uses the `buffalo_l` detection model on `CPUExecutionProvider`.
