"""Track the blue bottle cap and send screen-centre errors to the STM32."""

import sensor
import time
import machine


UART_BAUD = 115200
TARGET_THRESHOLDS = [(8, 78, -35, 35, -55, -8)]

MIN_PIXELS = 140
MIN_WIDTH = 10
MIN_HEIGHT = 10
MIN_ROUNDNESS = 0.28
MAX_ASPECT_ERROR = 0.60

SMOOTH_ALPHA = 0.55
LOCK_FRAMES = 3
LOCK_DISTANCE = 24
LOST_HOLD_FRAMES = 6
SEND_INTERVAL_MS = 40
DEBUG_INTERVAL_MS = 500


def find_target(img):
    blobs = img.find_blobs(
        TARGET_THRESHOLDS,
        pixels_threshold=MIN_PIXELS,
        area_threshold=MIN_PIXELS,
        merge=True,
        margin=8,
    )

    best = None
    best_score = -1.0
    for blob in blobs:
        if blob.pixels < MIN_PIXELS:
            continue
        if blob.w < MIN_WIDTH or blob.h < MIN_HEIGHT:
            continue
        if abs((blob.w / blob.h) - 1.0) > MAX_ASPECT_ERROR:
            continue
        if blob.roundness < MIN_ROUNDNESS:
            continue

        score = blob.pixels * (0.5 + blob.roundness)
        if score > best_score:
            best = blob
            best_score = score
    return best


sensor.reset()
sensor.set_pixformat(sensor.RGB565)
sensor.set_framesize(sensor.QVGA)
# This assembled bracket needs a full 180-degree correction.
sensor.set_vflip(True)
sensor.set_hmirror(True)

# Let auto exposure and white balance settle, then lock them so the threshold
# does not drift when the scene brightness changes.
sensor.skip_frames(time=2000)
sensor.set_auto_gain(False)
sensor.set_auto_whitebal(False)
sensor.skip_frames(time=300)

link = machine.UART(3, UART_BAUD)
clock = time.clock()

smooth_x = None
smooth_y = None
candidate_x = None
candidate_y = None
lock_count = 0
lost_frames = 0
last_send_ms = time.ticks_ms()
last_debug_ms = time.ticks_ms()
last_error = (0, 0)

print("GIMBAL_TRACK_READY")

while True:
    clock.tick()
    img = sensor.snapshot()
    blob = find_target(img)
    now_ms = time.ticks_ms()

    if blob is not None:
        raw_x = blob.cx
        raw_y = blob.cy

        if smooth_x is None:
            smooth_x = raw_x
            smooth_y = raw_y
            candidate_x = raw_x
            candidate_y = raw_y
            lock_count = 1
        else:
            smooth_x = int(smooth_x + SMOOTH_ALPHA * (raw_x - smooth_x))
            smooth_y = int(smooth_y + SMOOTH_ALPHA * (raw_y - smooth_y))

            if (
                abs(smooth_x - candidate_x) <= LOCK_DISTANCE
                and abs(smooth_y - candidate_y) <= LOCK_DISTANCE
            ):
                lock_count += 1
            else:
                candidate_x = smooth_x
                candidate_y = smooth_y
                lock_count = 1

        lost_frames = 0
        img.draw_rectangle(blob.rect, color=(255, 0, 0))
        img.draw_cross((raw_x, raw_y), color=(255, 0, 0), size=4)
    else:
        lost_frames += 1
        if lost_frames > LOST_HOLD_FRAMES:
            smooth_x = None
            smooth_y = None
            candidate_x = None
            candidate_y = None
            lock_count = 0

    centre_x = img.width() // 2
    centre_y = img.height() // 2
    img.draw_cross((centre_x, centre_y), color=(0, 255, 0), size=7)

    tracking = lock_count >= LOCK_FRAMES and smooth_x is not None
    if tracking:
        error_x = smooth_x - centre_x
        error_y = smooth_y - centre_y
        last_error = (error_x, error_y)
        img.draw_cross((smooth_x, smooth_y), color=(0, 255, 0), size=6)
        img.draw_string(
            (4, 4),
            "TRACK (%d,%d)" % (error_x, error_y),
            color=(0, 255, 0),
        )
    else:
        error_x = 0
        error_y = 0
        img.draw_string(
            (4, 4),
            "SEARCH  lock=%d" % lock_count,
            color=(255, 255, 0),
        )

    if time.ticks_diff(now_ms, last_send_ms) >= SEND_INTERVAL_MS:
        last_send_ms = now_ms
        if tracking:
            link.write("E,%d,%d\n" % (error_x, error_y))
        else:
            link.write("L\n")

    if time.ticks_diff(now_ms, last_debug_ms) >= DEBUG_INTERVAL_MS:
        last_debug_ms = now_ms
        print(
            "TRACK,%d,%d,%d,%.1f"
            % (tracking, last_error[0], last_error[1], clock.fps())
        )
