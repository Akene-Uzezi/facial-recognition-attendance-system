#!/usr/bin/env python3
import cv2
from insightface.app import FaceAnalysis

app = FaceAnalysis(
    name="buffalo_l", allowed_modules=["detection"], providers=["CPUExecutionProvider"]
)
app.prepare(ctx_id=-1, det_size=(320, 320))

cam = cv2.VideoCapture(0)

while True:
    ok, frame = cam.read()
    if not ok:
        break
    faces = app.get(frame)
    for face in faces:
        if face.det_score < 0.5:
            continue
        x1, y1, x2, y2 = face.bbox.astype(int)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        cv2.putText(
            frame,
            f"{face.det_score:.2f}",
            (x1, y1 - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )

        for x, y in face.kps.astype(int):
            cv2.circle(frame, (x, y), 3, (0, 0, 255), -1)
    cv2.imshow("faces", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cam.release()
cv2.destroyAllWindows()
