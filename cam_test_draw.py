import cv2

cam = cv2.VideoCapture(0)
while True:
    ok, frame = cam.read()
    if not ok:
        break
    cv2.rectangle(frame, (100, 100), (300, 300), (0, 255, 0), 2)

    cv2.putText(
        frame, "Student", (100, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
    )
    cv2.imshow("draw", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cam.release()
cv2.destroyAllWindows()
