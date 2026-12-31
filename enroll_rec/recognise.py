import argparse

import cv2

import numpy as np

from common import load_app, load_gallery

THRESHOLD = 0.4

parser = argparse.ArgumentParser()
parser.add_argument("--image", help="recognise faces in an image instead of the webcam")
args = parser.parse_args()

app = load_app()
gallery = load_gallery()
if not gallery:
    raise SystemError("Gallery is empty. Run enroll_rec/enroll.py first")


def match(emb):
    best_name, best_score = "unknown", -1.0
    for name, embs in gallery.items():
        score = float(np.max(np.stack(embs) @ emb))
        if score > best_score:
            best_name, best_score = name, score
    if best_score < THRESHOLD:
        return "unknown", best_score
    return best_name, best_score


def annotate(frame):
    for f in app.get(frame):
        name, score = match(f.normed_embedding)
        x1, y1, x2, y2 = f.bbox.astype(int)
        color = (0, 255, 0) if name != "unknown" else (0, 0, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame,
            f"{name} {score:.2f}",
            (x1, y1 - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
        )
        print(f"{name:12s} {score:.2f}")
    return frame


if args.image:
    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit("could not read image")
    cv2.namedWindow("recognise", cv2.WINDOW_NORMAL)
    cv2.imshow("recognise", annotate(img))
    while cv2.waitKey(50) & 0xFF not in (ord("q"), 27):
        pass
else:
    cam = cv2.VideoCapture(0)
    while True:
        ok, frame = cam.read()
        if not ok:
            break
        cv2.imshow("recognise", annotate(frame))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cam.release()

cv2.destroyAllWindows()
