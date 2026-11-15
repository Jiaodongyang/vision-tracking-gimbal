import cv2
from vision import find_red_ball, calc_error

cap = cv2.VideoCapture(0)

# 关掉自动白平衡/自动曝光，减少阈值漂移
# （不同摄像头支持程度不同，设不上也不影响运行）
cap.set(cv2.CAP_PROP_AUTO_WB, 0)
cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)

# 时间滤波用的"上一次的位置"
smooth_center = None
SMOOTH_A = 0.3      # 越小越平滑、越迟钝

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)

    # 找红球：现在返回 (中心, 掩膜, 半径)
    center, mask, radius = find_red_ball(frame)

    # 时间滤波：把这一帧的结果和上一帧做平滑，减少抖动
    if center is None:
        smooth_center = None          # 丢球就清零，避免追着旧位置
    elif smooth_center is None:
        smooth_center = center
    else:
        smooth_center = (
            int(smooth_center[0] + SMOOTH_A * (center[0] - smooth_center[0])),
            int(smooth_center[1] + SMOOTH_A * (center[1] - smooth_center[1])),
        )

    # 用平滑后的中心算偏差（控制用这个，不是原始 center）
    error = calc_error(smooth_center, frame.shape)

    # 在画面上画出来
    if smooth_center is not None:
        # 细圈 + 小十字：比粗圈更能看清"到底对在哪个点"
        cv2.circle(frame, smooth_center, radius, (0, 255, 0), 2)
        cv2.drawMarker(frame, smooth_center, (0, 255, 0),
                       cv2.MARKER_CROSS, 14, 2)
        cv2.putText(frame, f"red ball {smooth_center}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        if error is not None:
            err_x, err_y = error
            cv2.putText(frame, f"error:({err_x},{err_y})", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

    # 显示原画面和掩膜（放在 if 外面，每帧都要刷新）
    cv2.imshow("frame", frame)
    cv2.imshow("mask", mask)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
