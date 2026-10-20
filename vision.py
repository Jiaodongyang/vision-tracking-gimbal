import cv2
import numpy as np

# ==================== 参数：红色的 HSV 范围 ====================
# 红色在 HSV 里分两段（绕了一圈），所以有两组范围
LOWER_RED1 = np.array([0, 120, 70])     # 红1下限
UPPER_RED1 = np.array([10, 255, 255])   # 红1上限

LOWER_RED2 = np.array([170, 120, 70])   # 红2下限
UPPER_RED2 = np.array([180, 255, 255])  # 红2上限

def find_red_ball(frame):
    """
    输入一帧画面，返回红球的中心坐标 (x, y)
    找不到就返回 None
    """
    # 1. 把 BGR 转成 HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # 2. 做掩膜：只留下红色区域
    mask1 = cv2.inRange(hsv, LOWER_RED1, UPPER_RED1)
    mask2 = cv2.inRange(hsv, LOWER_RED2, UPPER_RED2)
    mask = mask1 + mask2
    
    # 3. 去噪：开运算去掉小噪点
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
    # 4. 找轮廓
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if len(contours) == 0:
        return None, mask
    
    # 5. 找最大的轮廓（就是红球）
    biggest = max(contours, key=cv2.contourArea)
    
    # 6. 算中心
    M = cv2.moments(biggest)
    if M["m00"] == 0:
        return None, mask
    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])
    
    return (cx, cy), mask

def calc_error(center,frame_shape):
    """
    计算红球中心和画面中心的偏差
    参数：
        center:红球中心(cx,cy)
        frame_shape:画面的(高，宽，通道数)
    返回：
        (err_x,err_y):水平和垂直偏差(像素)
        偏差为正 = 红球偏右/偏下，为负 = 偏左/偏上
    """
    frame_h, frame_w=frame_shape[:2]

    if center is None:
        return None

    cx,cy = center 
    center_x = frame_w // 2
    center_y = frame_h // 2

    err_x = cx - center_x
    err_y = cy - center_y

    return (err_x,err_y)