"""Step 1 of "Arthur finds Lenny": can the camera see Lenny, the yellow ball?

No robot yet. A window shows the camera feed and circles Lenny when it
finds him.

  - Pick the camera from the drop-down at the top. To use DroidCam over
    Wi-Fi instead, type its address into the same box, for example
    http://192.168.1.23:4747/video, and press Enter.
  - Click on Lenny in the picture to teach it Lenny's exact color in your
    lighting (do this if he isn't found, or other things get circled).
  - "Show mask" shows what the code thinks is Lenny-colored (white).

Run from src/:   python lenny_finder.py
"""
import base64
import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np

cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)   # hide "index out of range" noise while probing

MAX_CAMERAS = 6            # camera numbers probed for the drop-down
DISPLAY_W = 640            # preview width in the window
MIN_RADIUS_PX = 8          # ignore yellow specks smaller than this
MIN_ROUNDNESS = 0.5        # blob area / circle area; a ball is close to 1

# Default "yellow" in OpenCV HSV (hue 0-179). Clicking Lenny replaces this.
DEFAULT_LO = np.array([18, 90, 90])
DEFAULT_HI = np.array([38, 255, 255])


# ----------------------------------------------------------------------------
# Vision: find Lenny in one frame
# ----------------------------------------------------------------------------
def find_lenny(frame, lo, hi):
    """Returns ((x, y, radius) or None, mask). x, y, radius are in pixels."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lo, hi)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))  # fills the smile
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for c in contours:
        (x, y), r = cv2.minEnclosingCircle(c)
        if r < MIN_RADIUS_PX:
            continue
        roundness = cv2.contourArea(c) / (np.pi * r * r)
        if roundness < MIN_ROUNDNESS:
            continue
        if best is None or r > best[2]:
            best = (int(x), int(y), int(r))
    return best, mask


def color_range_from_click(frame, x, y):
    """Lenny's color range from a small patch around the clicked pixel."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    patch = hsv[max(0, y - 4):y + 5, max(0, x - 4):x + 5].reshape(-1, 3)
    h, s, v = np.median(patch, axis=0).astype(int)
    lo = np.array([max(0, h - 10), max(50, s - 70), max(50, v - 70)])
    hi = np.array([min(179, h + 10), 255, 255])
    return lo, hi


# ----------------------------------------------------------------------------
# Camera helpers
# ----------------------------------------------------------------------------
def working_cameras():
    found = []
    for i in range(MAX_CAMERAS):
        cap = cv2.VideoCapture(i)
        if cap.isOpened() and cap.read()[0]:
            found.append(f"Camera {i}")
        cap.release()
    return found


def parse_source(text):
    """'Camera 2' -> 2, '2' -> 2, a URL stays a URL."""
    text = text.strip()
    if text.lower().startswith("camera "):
        text = text[7:]
    return int(text) if text.isdigit() else text


# ----------------------------------------------------------------------------
# Window
# ----------------------------------------------------------------------------
class LennyFinder:
    def __init__(self, root):
        self.root = root
        self.cap = None
        self.frame = None
        self.scale = 1.0
        self.lo, self.hi = DEFAULT_LO.copy(), DEFAULT_HI.copy()
        root.title("Lenny finder")

        bar = ttk.Frame(root, padding=6)
        bar.pack(fill="x")
        ttk.Label(bar, text="Camera:").pack(side="left")
        self.camera_box = ttk.Combobox(bar, width=40)
        self.camera_box.pack(side="left", padx=4)
        self.camera_box.bind("<<ComboboxSelected>>", lambda e: self.open_camera())
        self.camera_box.bind("<Return>", lambda e: self.open_camera())
        ttk.Button(bar, text="Refresh list", command=self.refresh_cameras).pack(side="left")
        self.show_mask = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text="Show mask", variable=self.show_mask).pack(side="left", padx=8)
        ttk.Button(bar, text="Reset color", command=self.reset_color).pack(side="left")

        self.video = tk.Label(root, bg="black")
        self.video.pack()
        self.video.bind("<Button-1>", self.on_click)
        self.status = ttk.Label(root, text="", padding=6, font=("Segoe UI", 12))
        self.status.pack(fill="x")

        root.protocol("WM_DELETE_WINDOW", self.close)
        self.refresh_cameras()
        self.tick()

    def refresh_cameras(self):
        self.status.config(text="Looking for cameras...")
        self.root.update()
        cams = working_cameras()
        self.camera_box["values"] = cams
        if cams and not self.camera_box.get():
            self.camera_box.set(cams[0])
            self.open_camera()
        self.status.config(text=f"Found {len(cams)} camera(s). Pick one above, "
                                "or type a DroidCam URL and press Enter.")

    def open_camera(self):
        if self.cap:
            self.cap.release()
        source = parse_source(self.camera_box.get())
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            self.cap = None
            self.status.config(text=f"Couldn't open {source!r}.")

    def reset_color(self):
        self.lo, self.hi = DEFAULT_LO.copy(), DEFAULT_HI.copy()

    def on_click(self, event):
        if self.frame is None:
            return
        x, y = int(event.x / self.scale), int(event.y / self.scale)
        if 0 <= x < self.frame.shape[1] and 0 <= y < self.frame.shape[0]:
            self.lo, self.hi = color_range_from_click(self.frame, x, y)
            print(f"Lenny's color set from click: lo={self.lo.tolist()} hi={self.hi.tolist()}")

    def tick(self):
        ok, frame = self.cap.read() if self.cap else (False, None)
        if ok:
            self.frame = frame
            lenny, mask = find_lenny(frame, self.lo, self.hi)
            view = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR) if self.show_mask.get() else frame.copy()
            if lenny:
                x, y, r = lenny
                cv2.circle(view, (x, y), r, (0, 255, 0), 3)
                cv2.putText(view, "Lenny", (x - r, y - r - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                self.status.config(text=f"Found Lenny at x={x}, y={y} (radius {r} px)")
            else:
                self.status.config(text="Looking for Lenny...  (click on him to teach his color)")
            self.show(view)
        self.root.after(15, self.tick)

    def show(self, img):
        self.scale = DISPLAY_W / img.shape[1]
        img = cv2.resize(img, (DISPLAY_W, int(img.shape[0] * self.scale)))
        png = cv2.imencode(".png", img)[1].tobytes()
        self._photo = tk.PhotoImage(data=base64.b64encode(png))   # keep a reference
        self.video.config(image=self._photo)

    def close(self):
        if self.cap:
            self.cap.release()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    LennyFinder(root)
    root.mainloop()
