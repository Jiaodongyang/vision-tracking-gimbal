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
MAX_PIXELS = 25000
EDGE_MARGIN = 8
MAX_TRACK_JUMP = 100

SMOOTH_ALPHA = 0.55
LOCK_FRAMES = 3
LOCK_DISTANCE = 24
LOST_HOLD_FRAMES = 6
SEND_INTERVAL_MS = 40
DEBUG_INTERVAL_MS = 500


def find_target(img, last_raw_x, last_raw_y):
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
        if blob.pixels > MAX_PIXELS:
            continue
        if blob.w < MIN_WIDTH or blob.h < MIN_HEIGHT:
            continue
        if abs((blob.w / blob.h) - 1.0) > MAX_ASPECT_ERROR:
            continue
        if blob.roundness < MIN_ROUNDNESS:
            continue

        blob_x, blob_y, blob_w, blob_h = blob.rect
        if (
            blob_x < EDGE_MARGIN
            or blob_y < EDGE_MARGIN
            or blob_x + blob_w > img.width() - EDGE_MARGIN
            or blob_y + blob_h > img.height() - EDGE_MARGIN
        ):
            continue

        # Reject discontinuous jumps so a cyan cable or bracket cannot pull the
        # gimbal to the opposite side of the frame. The gate uses raw centres.
        if (
            last_raw_x is not None
            and last_raw_y is not None
            and abs(blob.cx - last_raw_x) + abs(blob.cy - last_raw_y)
            > MAX_TRACK_JUMP
        ):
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

# Let automatic camera controls settle, then lock the current exposure, gain,
# and white balance so the colour threshold remains repeatable during a run.
# Restart the script after a major lighting change to relearn a suitable exposure.
sensor.skip_frames(time=2000)
sensor.set_auto_exposure(False)
sensor.set_auto_gain(False)
sensor.set_auto_whitebal(False)
sensor.skip_frames(time=300)

link = machine.UART(3, UART_BAUD)
clock = time.clock()
uart_errors = 0


def send_line(line):
    global uart_errors

    try:
        return link.write(line)
    except Exception:
        # Keep the vision loop alive after a transient UART failure. The counter
        # makes lost writes visible during the next debug report.
        uart_errors += 1
        return None

smooth_x = None
smooth_y = None
candidate_x = None
candidate_y = None
last_raw_x = None
last_raw_y = None
lock_count = 0
lost_frames = 0
last_send_ms = time.ticks_ms()
last_debug_ms = time.ticks_ms()

print("GIMBAL_TRACK_READY")

while True:
    clock.tick()
    img = sensor.snapshot()
    blob = find_target(img, last_raw_x, last_raw_y)
    now_ms = time.ticks_ms()

    if blob is not None:
        raw_x = blob.cx
        raw_y = blob.cy
        last_raw_x = raw_x
        last_raw_y = raw_y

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
            last_raw_x = None
            last_raw_y = None
            lock_count = 0

    centre_x = img.width() // 2
    centre_y = img.height() // 2
    img.draw_cross((centre_x, centre_y), color=(0, 255, 0), size=7)

    # A held coordinate may be used for smoothing, but it must never be sent as
    # a valid tracking error when the current frame has no detected target.
    tracking = blob is not None and lock_count >= LOCK_FRAMES and smooth_x is not None
    if tracking:
        error_x = smooth_x - centre_x
        error_y = smooth_y - centre_y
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
            send_line("E,%d,%d\n" % (error_x, error_y))
        else:
            send_line("L\n")

    if time.ticks_diff(now_ms, last_debug_ms) >= DEBUG_INTERVAL_MS:
        last_debug_ms = now_ms
        if tracking:
            print(
                "TRACK,1,%d,%d,%.1f,%d"
                % (error_x, error_y, clock.fps(), uart_errors)
            )
        else:
            print(
                "TRACK,0,0,0,%.1f,%d"
                % (clock.fps(), uart_errors)
            )
