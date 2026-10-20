import cv2
from vision import find_red_ball

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)

    # 找红球
    center, mask = find_red_ball(frame)

    # 在画面上画出来
    if center is not None:
        cv2.circle(frame, center, 15, (0, 255, 0), 3)
        cv2.putText(frame, f"red ball {center}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # 显示原画面和掩膜
    cv2.imshow("frame", frame)
    cv2.imshow("mask", mask)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

import cv2
from vision import find_red_ball,calc_error
cap = cv2.VideoCapture(0)
while True:
    ret,frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame,1)
    center,mask = find_red_ball(frame)
    error = calc_error(center,frame.shape)
    if center is not None:
        cv2.circle(frame,center,15,(0,255,0),3)
        cv2.putText(frame,f"red ball {center}",(20,40),
                    cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,255,0),2)

if error is not None:
    err_x, err_y = error
    cv2.putText(frame,f"error:({err_x},{err_y})",(20,80),
                cv2.FONT_HERSHEY_SIMPLEX,0.8,(255,0,0),2)

    cv2.imshow("frame",frame)
    cv2.imshow("mask",mask)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
