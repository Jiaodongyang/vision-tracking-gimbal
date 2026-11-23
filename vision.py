import cv2
import numpy as np

# ==================== 参数：红色的 HSV 范围 ====================
# 红色在 HSV 里分两段（绕了一圈），所以有两组范围
LOWER_RED1 = np.array([0,   120, 50])     # 红1下限
UPPER_RED1 = np.array([10, 255, 255])   # 红1上限

LOWER_RED2 = np.array([170, 120, 50])   # 红2下限
UPPER_RED2 = np.array([180, 255, 255])  # 红2上限

# 小于这个像素面积的轮廓一律当噪点丢掉
# 参考：640x480 下球直径 40 像素时面积约 1250，取 40% 左右
MIN_AREA = 500

def find_red_ball(frame):
    """
    输入一帧画面，返回 (中心, 掩膜, 半径)
        中心：(cx, cy)，找不到时为 None
        掩膜：二值图，调试时看它最直观
        半径：最小外接圆半径，画圈时正好套住球
    """
    # 1. 把 BGR 转成 HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # 2. 做掩膜：只留下红色区域
    mask1 = cv2.inRange(hsv, LOWER_RED1, UPPER_RED1)
    mask2 = cv2.inRange(hsv, LOWER_RED2, UPPER_RED2)
    # 用 bitwise_or 而不是 +：两块掩膜万一重叠，+ 会 uint8 溢出
    mask = cv2.bitwise_or(mask1, mask2)
    
    # 3. 形态学：先开运算去噪点，再闭运算补反光造成的洞
    kernel = np.ones((7, 7), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    # 4. 找轮廓
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if len(contours) == 0:
        return None, mask, 0
    
    # 5. 找最大的轮廓（就是红球）
    biggest = max(contours, key=cv2.contourArea)

    # 6. 面积过滤：太小的当噪点，避免"跳到别的东西上"
    if cv2.contourArea(biggest) < MIN_AREA:
        return None, mask, 0
    
    # 7. 算中心（图像矩 = 白色区域的加权平均位置）
    M = cv2.moments(biggest)
    if M["m00"] == 0:
        return None, mask, 0
    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])

    # 8. 算半径
    # 用面积反推等效圆半径 sqrt(area/π)，而不是 minEnclosingCircle：
    # 后者必须包住轮廓上的每个点，一根小毛刺就会把半径撑大
    radius = int(np.sqrt(cv2.contourArea(biggest) / np.pi))

    return (cx, cy), mask, radius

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
