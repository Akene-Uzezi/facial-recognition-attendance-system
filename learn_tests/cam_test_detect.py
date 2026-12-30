#!/usr/bin/env python3
import cv2
from insightface.app import FaceAnalysis

app = FaceAnalysis(
    name="buffalo_l", allowed_modules=["detection"], providers=["CPUExecutionProvider"]
)
app.prepare(ctx_id=-1, det_size=(640, 640))

img = cv2.imread("photo_1.jpg")
if img is None:
    raise SystemExit("Could not read photo")
faces = app.get(img)
print("faces found:", len(faces))

for face in faces:
    x1, y1, x2, y2 = face.bbox.astype(int)
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

    for x, y in face.kps.astype(int):
        cv2.circle(img, (x, y), 3, (0, 0, 255), -1)

    cv2.putText(
        img,
        f"{face.det_score:.2f}",
        (x1, y1 - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2,
    )

cv2.namedWindow("detections", cv2.WINDOW_NORMAL)
cv2.resizeWindow("detections", 1000, 700)
cv2.imshow("detections", img)

while True:
    key = cv2.waitKey(50) & 0xFF
    if key in (ord("q"), 27):
        break
    if cv2.getWindowProperty("detections", cv2.WND_PROP_VISIBLE) < 1:
        break
cv2.destroyAllWindows()
