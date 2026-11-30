"""Stream a compact RGB565 preview over the OpenMV USB serial console."""

import sensor
import ubinascii


TARGET_THRESHOLDS = [(8, 78, -35, 35, -55, -8)]
MIN_PIXELS = 80
# The camera is mounted sideways on the temporary bracket.  The assembled
# image needed a 180-degree correction to put the face upright.
ROTATE_IMAGE_180 = True


def select_target(blobs):
    best = None
    best_score = -1.0

    for blob in blobs:
        if blob.pixels < MIN_PIXELS:
            continue

        score = blob.pixels * (0.5 + blob.roundness)
        if score > best_score:
            best = blob
            best_score = score

    return best


sensor.reset()
sensor.set_pixformat(sensor.RGB565)
sensor.set_framesize(sensor.QQVGA)
if ROTATE_IMAGE_180:
    sensor.set_vflip(True)
    sensor.set_hmirror(True)
sensor.skip_frames(time=2000)
sensor.set_auto_gain(False)
sensor.set_auto_whitebal(False)
sensor.skip_frames(time=300)

while True:
    image = sensor.snapshot()

    targets = image.find_blobs(
        TARGET_THRESHOLDS,
        pixels_threshold=MIN_PIXELS,
        area_threshold=MIN_PIXELS,
        merge=True,
        margin=8,
    )
    target = select_target(targets)

    center = (image.width() // 2, image.height() // 2)
    image.draw_cross(center, color=(0, 255, 0), size=8)

    if target is not None:
        image.draw_rectangle(target.rect, color=(255, 0, 0))
        image.draw_cross((target.cx, target.cy), color=(255, 0, 0), size=5)
        found = 1
        target_x = target.cx
        target_y = target.cy
    else:
        found = 0
        target_x = -1
        target_y = -1

    encoded = ubinascii.b2a_base64(image.bytearray()).strip().decode()
    print(
        "FRAME,%d,%d,%d,%d,%d,%s"
        % (
            image.width(),
            image.height(),
            found,
            target_x,
            target_y,
            encoded,
        )
    )
