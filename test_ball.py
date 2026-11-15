import time

import cv2
from vision import find_red_ball, calc_error

# ==================== 摄像头配置 ====================
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)

# ★ 关键：只缓冲 1 帧
#   默认情况下驱动会积压好几帧，你处理的是"几帧之前的画面"，
#   表现出来就是"圈总是慢半拍、脱节"。
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

# 只关自动白平衡（它会让颜色阈值漂移）
# 自动曝光先留着——固定曝光后低光下曝光时间变长，帧率会掉，反而更卡
cap.set(cv2.CAP_PROP_AUTO_WB, 0)

# ==================== 时间滤波 ====================
smooth_center = None
SMOOTH_A = 0.3      # 越小越平滑但越迟钝；越大越跟手但越抖

prev_t = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)

    # 找红球：返回 (中心, 掩膜, 半径)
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
        # 红点 = 这一帧检测到的原始位置
        # 绿圈 = 平滑后的位置
        # 两者的距离，就是你眼睛看到的"滞后量"
        cv2.circle(frame, center, 3, (0, 0, 255), -1)
        cv2.circle(frame, smooth_center, radius, (0, 255, 0), 2)
        cv2.drawMarker(frame, smooth_center, (0, 255, 0),
                       cv2.MARKER_CROSS, 14, 2)
        cv2.putText(frame, f"red ball {smooth_center}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        if error is not None:
            err_x, err_y = error
            cv2.putText(frame, f"error:({err_x},{err_y})", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

    # 显示帧率：判断"卡"是延迟还是算力不够
    now = time.time()
    fps = 1.0 / max(now - prev_t, 1e-6)
    prev_t = now
    cv2.putText(frame, f"FPS {fps:.0f}", (20, frame.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    # 显示原画面和掩膜（放在 if 外面，每帧都要刷新）
    cv2.imshow("frame", frame)
    cv2.imshow("mask", mask)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
