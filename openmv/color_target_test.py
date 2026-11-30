"""OpenMV H7 colour-target detection and screen-centre error test.

Run this file from OpenMV IDE.  The Frame Buffer shows:
  red rectangle   candidate returned by find_blobs()
  red cross       raw blob centre
  green circle    smoothed centre used by the controller later
  green cross     screen centre

The default target is a blue bottle cap.  TARGET_THRESHOLDS uses Lab colour
values, not OpenCV HSV.  With the cap in front of the camera, open
Tools -> Machine Vision -> Threshold Editor, select RGB565, and use the
editor to generate a narrower threshold under the actual lighting.

When the red ball arrives, change only TARGET_NAME and TARGET_THRESHOLDS.
"""

import sensor
import time


TARGET_NAME = "blue_bottle_cap"

# (L min, L max, A min, A max, B min, B max)
# Broad blue starting range.  Calibrate it in the Threshold Editor so the
# cap stays visible without also selecting the background.
TARGET_THRESHOLDS = [(0, 100, -45, 80, -128, -5)]

MIN_PIXELS = 120
MIN_ROUNDNESS = 0.30
MAX_ASPECT_ERROR = 0.55
SMOOTH_ALPHA = 0.55
LOST_HOLD_FRAMES = 8
PRINT_INTERVAL_MS = 200


def select_best_target(blobs):
    """Reject small/elongated blobs, then prefer the largest round candidate."""
    best = None
    best_score = -1.0

    for blob in blobs:
        width = blob.w
        height = blob.h
        if blob.pixels < MIN_PIXELS or width < 8 or height < 8:
            continue

        aspect_error = abs((width / height) - 1.0)
        if aspect_error > MAX_ASPECT_ERROR:
            continue

        roundness = blob.roundness
        if roundness < MIN_ROUNDNESS:
            continue

        score = blob.pixels * (0.5 + roundness)
        if score > best_score:
            best = blob
            best_score = score

    return best


sensor.reset()
sensor.set_pixformat(sensor.RGB565)
sensor.set_framesize(sensor.QVGA)

# Let auto exposure/white balance settle before locking them.  Keeping a
# locked setting makes the Lab colour threshold repeatable.
sensor.skip_frames(time=2000)
sensor.set_auto_gain(False)
sensor.set_auto_whitebal(False)
sensor.skip_frames(time=300)

clock = time.clock()
smooth_center = None
lost_frames = 0
last_print_ms = time.ticks_ms()

print("OPENMV_COLOUR_TARGET_TEST_READY")
print("TARGET_NAME=", TARGET_NAME)
print("THRESHOLD=", TARGET_THRESHOLDS[0])

while True:
    clock.tick()
    img = sensor.snapshot()

    blobs = img.find_blobs(
        TARGET_THRESHOLDS,
        pixels_threshold=MIN_PIXELS,
        area_threshold=MIN_PIXELS,
        merge=True,
        margin=12,
    )
    target = select_best_target(blobs)

    if target is not None:
        raw_center = (target.cx, target.cy)
        lost_frames = 0

        if smooth_center is None:
            smooth_center = raw_center
        else:
            smooth_center = (
                int(
                    smooth_center[0]
                    + SMOOTH_ALPHA * (raw_center[0] - smooth_center[0])
                ),
                int(
                    smooth_center[1]
                    + SMOOTH_ALPHA * (raw_center[1] - smooth_center[1])
                ),
            )

        img.draw_rectangle(target.rect, color=(255, 0, 0))
        img.draw_cross(raw_center, color=(255, 0, 0))
        img.draw_circle(
            (smooth_center[0], smooth_center[1], max(4, target.w // 2)),
            color=(0, 255, 0),
        )
    else:
        lost_frames += 1
        if lost_frames > LOST_HOLD_FRAMES:
            smooth_center = None

    screen_center = (img.width() // 2, img.height() // 2)
    img.draw_cross(screen_center, color=(0, 255, 0))

    error = None
    if smooth_center is not None:
        smooth_center_x, smooth_center_y = smooth_center
        error = (
            smooth_center_x - screen_center[0],
            smooth_center_y - screen_center[1],
        )
        img.draw_cross(
            (smooth_center_x, smooth_center_y),
            color=(0, 255, 0),
        )
        img.draw_string(
            (4, 4),
            "error=(%d,%d)" % error,
            color=(0, 255, 0),
        )

    img.draw_string(
        (4, img.height() - 18),
        "FPS %.1f" % clock.fps(),
        color=(255, 255, 0),
    )

    now_ms = time.ticks_ms()
    if time.ticks_diff(now_ms, last_print_ms) >= PRINT_INTERVAL_MS:
        last_print_ms = now_ms
        if target is not None and error is not None:
            print(
                "TARGET,1,%d,%d,%d,%d,%.2f,%.1f"
                % (
                    error[0],
                    error[1],
                    target.w,
                    target.h,
                    target.roundness,
                    clock.fps(),
                )
            )
        else:
            print("TARGET,0")
