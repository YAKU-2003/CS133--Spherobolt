"""Standalone keyboard driver for Arthur the Sphero BOLT — no camera, no gestures.

Hold W/A/S/D to drive (diagonals work: W+D = 45 degrees). Arthur moves while a key
is held and stops the instant you let go. Keys are read with GetAsyncKeyState,
which reports real held/released state with no OS key-repeat delay.

Controls (with the "Arthur Drive" window focused):
  W/A/S/D   drive (hold)
  + / -     speed up / slow down
  space     emergency stop
  x         recalibrate forward to the direction Arthur is facing
  Esc       quit

Latency settings (command interval, fire-and-forget driving) live at the top
of arthur_fast.py.
"""
import time, threading
import cv2
import numpy as np

import arthur_fast as af       # must come before any other spherov2 import
from spherov2.sphero_edu import SpheroEduAPI
from spherov2.types import Color

WINDOW = "Arthur Drive"
SPEED_STEP = 25
MIN_SPEED, MAX_SPEED = 25, 255
START_SPEED = 150
POLL_SEC = 0.02              # ~50Hz key polling


def speed_color(speed):
    """Green when slow, shading to red at full speed."""
    f = (speed - MIN_SPEED) / (MAX_SPEED - MIN_SPEED)
    return int(255 * f), int(200 * (1 - f)), 0


def draw_hud(speed, heading, moving):
    img = np.zeros((190, 460, 3), np.uint8)
    r, g, _ = speed_color(speed)
    cv2.putText(img, f"speed {speed}/255", (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, g, r), 2)
    status = f"MOVING  heading {heading}" if moving else "stopped"
    cv2.putText(img, status, (15, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (255, 255, 255) if moving else (150, 150, 150), 2)
    for i, line in enumerate(["hold WASD = drive    +/- = speed",
                              "space = stop   x = recalibrate   Esc = quit"]):
        cv2.putText(img, line, (15, 135 + i * 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
    return img


def drive(b, toy):
    speed = START_SPEED
    sender = af.DriveSender(toy)
    b.set_main_led(Color(*speed_color(speed)))

    cv2.namedWindow(WINDOW)
    print("Driving. Click the 'Arthur Drive' window, then hold WASD.")
    try:
        while True:
            # --- one-shot keys (speed, recalibrate, quit) ---
            k = cv2.waitKey(1) & 0xFF
            if k == 27:
                break
            elif k in (ord('='), ord('+'), ord('-'), ord('_')):
                step = SPEED_STEP if k in (ord('='), ord('+')) else -SPEED_STEP
                speed = max(MIN_SPEED, min(MAX_SPEED, speed + step))
                sender.invalidate()      # a held key picks up the new speed now
                # LED color is cosmetic — set it off the loop so it never adds lag
                threading.Thread(target=b.set_main_led, args=(Color(*speed_color(speed)),),
                                 daemon=True).start()
            elif k == ord('x'):
                af.stop(toy, sender.heading)
                try:
                    b.reset_aim()
                except Exception:
                    pass
                sender.heading = 0
                sender.invalidate()
                print("-- forward recalibrated --")

            # --- held keys (driving) ---
            heading, _ = sender.update(af.wasd_heading(WINDOW), speed)

            cv2.imshow(WINDOW, draw_hud(speed, sender.heading, heading is not None))
            time.sleep(POLL_SEC)
    finally:
        try:
            af.stop(toy, sender.heading)
        except Exception:
            pass
        cv2.destroyAllWindows()


def find_bolt_on_clean_thread():
    """Scan on a fresh thread so no COM apartment state from the main thread
    interferes with the BLE scanner."""
    result = {}
    def _scan():
        try:
            result["toy"] = af.find_named_bolt()
        except Exception as e:
            result["error"] = e
    t = threading.Thread(target=_scan)
    t.start()
    t.join()
    if "error" in result:
        raise result["error"]
    return result["toy"]


if __name__ == "__main__":
    print(f"Connecting to {af.BOLT_NAME} — shake it awake...")
    toy = find_bolt_on_clean_thread()
    print(f"Connected to {toy.name}")
    with SpheroEduAPI(toy) as b:
        af.speed_up(toy)
        drive(b, toy)
