import cv2

cam = cv2.VideoCapture(0)
count = 0

while True:
    ok, frame = cam.read()
    if not ok:
        break
    cv2.imshow("camera", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("s"):
        cv2.imwrite(f"photo_{count}.jpg", frame)
        print("saved", count)
        count += 1
    elif key == ord("q"):
        break
cam.release()
cv2.destroyAllWindows()
