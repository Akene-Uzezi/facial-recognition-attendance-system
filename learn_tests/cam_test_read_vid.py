import cv2

cam = cv2.VideoCapture("sprout1.mkv")
frame_number = 0
while True:
    ok, frame = cam.read()
    if not ok:
        break
    frame_number += 1
    cv2.imshow("video", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cam.release()
cv2.destroyAllWindows()
print("frames read: ", frame_number)
