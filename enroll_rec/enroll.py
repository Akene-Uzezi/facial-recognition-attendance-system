import sys
import cv2
from common import load_app, load_gallery, save_gallery

if len(sys.argv) < 2:
    raise SystemError("Usage: python enroll_rec/enroll.py <name>")
name = sys.argv[1]
TARGET = 8

app = load_app()
gallery = load_gallery()
gallery.setdefault(name, [])

cam = cv2.VideoCapture(0)
while True:
    ok, frame = cam.read()
    if not ok:
        break

    faces = app.get(frame)
    shown = frame.copy()
    for f in faces:
        x1, y1, x2, y2 = f.bbox.astype(int)
        cv2.rectangle(shown, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(
        shown,
        f"{name}: {len(gallery[name])}/{TARGET} space=capture q=quit",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2,
    )
    cv2.imshow("enroll", shown)
    key = cv2.waitKey(1) & 0xFF
    if key == ord(" "):
        if len(faces) == 1:
            gallery[name].append(faces[0].normed_embedding)
            print("captured", len(gallery[name]))
        else:
            print(f"need exactly one face in view, saw {len(faces)}")
    elif key == ord("q") or len(gallery[name]) >= TARGET:
        break

cam.release()
cv2.destroyAllWindows()
save_gallery(gallery)
print(f"saved {len(gallery[name])} embeddings for {name}")
