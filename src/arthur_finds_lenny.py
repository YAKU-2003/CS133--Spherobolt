"""Step 2 of "Arthur finds Lenny": Arthur drives to Lenny and says a line.

A camera looks down at the floor and sees both balls:
  - Lenny, the yellow ball (same detection as lenny_finder.py)
  - Arthur, the BOLT, glowing solid red

Obstacles: anything blue, white or black counts as an obstacle (tick which
colors to use in the window; click an object to add its exact color).
Arthur plans a route around them with A* and replans as he moves.

Steps:
  1. Shake Arthur awake, then start the script. It connects to him right
     away and turns his lights solid red, so the camera can see him.
  2. Pick the camera (same drop-down as lenny_finder.py).
  3. Check that both are circled: green = Lenny, red = Arthur.
     Obstacles get a blue outline. If something is missed, pick
     "Click teaches: Lenny / Arthur / Obstacles" and click on it.
  4. "Go find Lenny". The first time, Arthur makes two short test moves so the
     code learns how his directions line up with the camera picture. Then he
     drives to Lenny, stops next to him, and plays one of the clips in
     Downloads/arthur_voice.

Run from src/:   python arthur_finds_lenny.py
"""
import ctypes
import glob
import itertools
import math
import os
import random
import threading
import time
import tkinter as tk
from tkinter import ttk

import heapq

import cv2
import numpy as np

import arthur_fast as af                     # must come before any spherov2 import
from spherov2.sphero_edu import SpheroEduAPI
from spherov2.types import Color
from lenny_finder import LennyFinder, find_lenny

VOICE_DIR = os.path.join(os.path.expanduser("~"), "Downloads", "arthur_voice")
SKIP_CLIPS = {"screaming_lenny.mp3"}     # clips in VOICE_DIR that are never played

# Arthur's red glow in OpenCV HSV. Red sits at both ends of the hue scale.
ARTHUR_LO = np.array([0, 80, 120])
ARTHUR_HI = np.array([10, 255, 255])
ARTHUR_LO2 = np.array([170, 80, 120])       # second red band (hue 170-179)
ARTHUR_HI2 = np.array([179, 255, 255])
ARTHUR_MIN_RADIUS_PX = 6

DRIVE_SPEED_MAX = 70           # 0-255; slow and steady while approaching
DRIVE_SPEED_MIN = 35
ARRIVE_GAP_PX = 25             # stop when the balls' edges are this close (pixels)
LOST_SEC = 0.6                 # stop if either ball hasn't been seen for this long
CONTROL_HZ = 10
CAL_SPEED, CAL_SEC = 50, 0.8   # the two short test moves
CAL_MIN_MOVE_PX = 15
STILL_PX, STILL_SEC = 4, 0.5   # "Arthur has stopped" = moved < STILL_PX for STILL_SEC (in the camera)
STILL_TIMEOUT_SEC = 4.0        # phone cameras can lag ~0.5 s behind; wait for the picture to settle
# While driving, compare where Arthur is told to go with where the camera sees
# him go; if he's clearly going the wrong way, flip the direction mapping.
CHECK_AFTER_SEC = 0.5          # heading must be steady this long before checking
CHECK_WINDOW_SEC = 0.5
CHECK_MIN_MOVE_PX = 12
MAX_PREDICT_PX = 60            # cap on how far ahead the lag compensation may guess

# Obstacle colors, as OpenCV HSV ranges (hue 0-179). White and black have no
# hue, so they're picked out by low saturation + brightness instead.
OBSTACLE_COLORS = {
    "Blue":  (np.array([95, 80, 50]), np.array([130, 255, 255])),
    "White": (np.array([0, 0, 200]), np.array([179, 40, 255])),
    "Black": (np.array([0, 0, 0]), np.array([179, 255, 50])),
}
OBST_MIN_AREA_PX = 150         # ignore specks smaller than this
CELL_PX = 12                   # A* grid square size, in pixels
EDGE_MARGIN_PX = 12            # never plan closer than Arthur's radius + this
COMFORT_PX = 18                # prefer staying this much farther away still
COMFORT_COST = 4.0             # how strongly (0 = don't care)
REPLAN_SEC = 0.3
LED_REFRESH_SEC = 3.0          # re-send Arthur's red lights this often so they never go dark


# ----------------------------------------------------------------------------
# Vision: Arthur (red glow)
# ----------------------------------------------------------------------------
def find_arthur(frame, bands):
    """bands: list of (lo, hi) HSV ranges. Returns ((x, y, r) or None, mask)."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in bands:
        mask |= cv2.inRange(hsv, lo, hi)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))  # bright LED centers look white
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, mask
    (x, y), r = cv2.minEnclosingCircle(max(contours, key=cv2.contourArea))
    if r < ARTHUR_MIN_RADIUS_PX:
        return None, mask
    return (int(x), int(y), int(r)), mask


# ----------------------------------------------------------------------------
# Vision: obstacles (blue / white / black / a clicked color)
# ----------------------------------------------------------------------------
def find_obstacles(frame, bands, ignore=()):
    """bands: list of (lo, hi) HSV ranges. ignore: (x, y, r) circles to leave
    out, i.e. Arthur (his bright glow can look white) and Lenny (his smile is
    black). Returns (list of contours, filled mask of all obstacles)."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in bands:
        mask |= cv2.inRange(hsv, lo, hi)
    for x, y, r in ignore:
        cv2.circle(mask, (x, y), int(r * 1.3) + 8, 0, -1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) >= OBST_MIN_AREA_PX]
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 255, -1)
    return contours, filled


# ----------------------------------------------------------------------------
# Planning: A* on a grid laid over the camera picture
# ----------------------------------------------------------------------------
def _grid(mask, grow_px):
    """Grow obstacles by grow_px, then shrink to one True/False per grid square."""
    k = 2 * int(grow_px) + 1
    grown = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    h, w = mask.shape
    return cv2.resize(grown, (w // CELL_PX, h // CELL_PX), interpolation=cv2.INTER_AREA) > 0


def _line_squares(a, b):
    """Grid squares crossed by the straight line from square a to square b."""
    n = max(abs(b[0] - a[0]), abs(b[1] - a[1])) * 2 + 1
    cells = []
    for t in np.linspace(0, 1, n):
        rc = (round(a[0] + (b[0] - a[0]) * t), round(a[1] + (b[1] - a[1]) * t))
        if not cells or cells[-1] != rc:
            cells.append(rc)
    return cells


def plan_path(obstacle_mask, start_xy, goal_xy, arthur_r):
    """A* from Arthur to Lenny around the obstacles. Returns a list of pixel
    waypoints (start ... goal), or None if there's no way through."""
    obstacle_mask = obstacle_mask.copy()
    h, w = obstacle_mask.shape
    cv2.rectangle(obstacle_mask, (0, 0), (w - 1, h - 1), 255, 2)   # the picture's edge is a wall too,
                                                                    # so he never leaves the camera's view
    hard = _grid(obstacle_mask, arthur_r + EDGE_MARGIN_PX)           # Arthur would touch
    soft = _grid(obstacle_mask, arthur_r + EDGE_MARGIN_PX + COMFORT_PX)  # uncomfortably close
    rows, cols = hard.shape
    cell = lambda xy: (min(rows - 1, max(0, int(xy[1] // CELL_PX))),
                       min(cols - 1, max(0, int(xy[0] // CELL_PX))))
    start, goal = cell(start_xy), cell(goal_xy)
    hard[start] = hard[goal] = False          # he's already there / that's where he must go
    # If he's already too close to something (or the picture edge), let him
    # drive out of that zone instead of declaring there's no way through.
    touching = _grid(obstacle_mask, 0)        # squares that really contain an obstacle
    rr, cc = np.ogrid[:rows, :cols]
    near_start = (rr - start[0]) ** 2 + (cc - start[1]) ** 2 <= ((arthur_r + EDGE_MARGIN_PX) / CELL_PX + 1) ** 2
    hard[near_start & ~touching] = False

    steps = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    dist = lambda a, b: math.hypot(a[0] - b[0], a[1] - b[1])
    best = {start: 0.0}
    came = {}
    todo = [(dist(start, goal), start)]
    while todo:
        _, cur = heapq.heappop(todo)
        if cur == goal:
            break
        for dr, dc in steps:
            nxt = (cur[0] + dr, cur[1] + dc)
            if not (0 <= nxt[0] < rows and 0 <= nxt[1] < cols) or hard[nxt]:
                continue
            if dr and dc and (hard[cur[0] + dr, cur[1]] or hard[cur[0], cur[1] + dc]):
                continue                       # don't cut diagonally past a corner
            cost = best[cur] + math.hypot(dr, dc) * (1 + COMFORT_COST * soft[nxt])
            if cost < best.get(nxt, float("inf")):
                best[nxt], came[nxt] = cost, cur
                heapq.heappush(todo, (cost + dist(nxt, goal), nxt))
    else:
        return None
    if goal != start and goal not in came:
        return None

    path = [goal]
    while path[-1] != start:
        path.append(came[path[-1]])
    path.reverse()
    # straighten: skip squares that a straight line can cut past
    straight = [path[0]]
    i = 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1:
            line = _line_squares(path[i], path[j])
            # a shortcut must not touch anything, and must not run closer to
            # obstacles for longer than the A* route itself did
            if (not any(hard[rc] for rc in line[1:-1])
                    and sum(soft[rc] for rc in line) <= sum(soft[rc] for rc in path[i:j + 1])):
                break
            j -= 1
        straight.append(path[j])
        i = j
    to_px = lambda rc: (rc[1] * CELL_PX + CELL_PX // 2, rc[0] * CELL_PX + CELL_PX // 2)
    pts = [to_px(rc) for rc in straight]
    pts[0], pts[-1] = tuple(start_xy), tuple(goal_xy)
    return pts


def screen_angle(dx, dy):
    """Direction of a move on screen: 0 = up, 90 = right (clockwise, like a compass)."""
    return math.degrees(math.atan2(dx, -dy)) % 360


def wrap180(a):
    return (a + 180) % 360 - 180


# ----------------------------------------------------------------------------
# Voice
# ----------------------------------------------------------------------------
_mci = ctypes.windll.winmm
_alias = itertools.cycle(range(4))
_last_clip = None


def say_random_line():
    """Play a random Lenny clip from VOICE_DIR (never the same one twice in a row)."""
    global _last_clip
    clips = sorted(c for c in glob.glob(os.path.join(VOICE_DIR, "*lenny*.mp3"))   # only the Lenny lines
                   if os.path.basename(c) not in SKIP_CLIPS)
    if not clips:
        print(f"No clips found in {VOICE_DIR}")
        return None
    choices = [c for c in clips if c != _last_clip] or clips
    clip = random.choice(choices)
    _last_clip = clip
    say(os.path.basename(clip))
    return os.path.basename(clip)


def say(name):
    """Play VOICE_DIR/name without waiting; returns its length in seconds (0 if missing)."""
    path = os.path.join(VOICE_DIR, name)
    if not os.path.exists(path):
        print(f"(missing clip: {path})")
        return 0.0
    a = f"lenny{next(_alias)}"
    _mci.mciSendStringW(f"close {a}", None, 0, None)
    _mci.mciSendStringW(f'open "{path}" type mpegvideo alias {a}', None, 0, None)
    buf = ctypes.create_unicode_buffer(64)
    _mci.mciSendStringW(f"status {a} length", buf, 64, None)
    _mci.mciSendStringW(f"play {a}", None, 0, None)
    try:
        return int(buf.value) / 1000
    except ValueError:
        return 3.0


# ----------------------------------------------------------------------------
# Window: camera + both balls + robot buttons
# ----------------------------------------------------------------------------
class ArthurFindsLenny(LennyFinder):
    def __init__(self, root):
        # set up before LennyFinder.__init__, which starts the frame loop
        self.arthur_bands = [(ARTHUR_LO, ARTHUR_HI), (ARTHUR_LO2, ARTHUR_HI2)]
        self.seen = {"arthur": None, "lenny": None}   # name -> (x, y, r, time)
        self.robot_status = "Not connected."
        self.mode = "idle"                             # idle / go
        self.quit = threading.Event()
        self.toy = None
        self.cal = None                                # (offset_deg, sign)
        self.lag = 0.0                                 # camera delay, measured in the test moves
        self.taught_obstacle = None                    # (lo, hi) from a click, or None
        self.obstacle_mask = None
        self.path = None
        super().__init__(root)
        root.title("Arthur finds Lenny")

        bar = ttk.Frame(root, padding=6)
        bar.pack(fill="x")
        self.connect_btn = ttk.Button(bar, text="Reconnect Arthur", command=self.connect)
        self.connect_btn.pack(side="left")
        ttk.Button(bar, text="Go find Lenny", command=lambda: self.set_mode("go")).pack(side="left", padx=4)
        ttk.Button(bar, text="Stop", command=lambda: self.set_mode("idle")).pack(side="left")
        ttk.Button(bar, text="Redo test moves", command=self.forget_calibration).pack(side="left", padx=4)
        ttk.Label(bar, text="   Click teaches:").pack(side="left")
        self.teach = tk.StringVar(value="Lenny")
        for name in ("Lenny", "Arthur", "Obstacles"):
            ttk.Radiobutton(bar, text=name, value=name, variable=self.teach).pack(side="left")
        cbar = ttk.Frame(root, padding=(6, 0, 6, 6))
        cbar.pack(fill="x")
        ttk.Label(cbar, text="Obstacle colors:").pack(side="left")
        self.obstacle_on = {}
        for name in OBSTACLE_COLORS:
            self.obstacle_on[name] = tk.BooleanVar(value=True)
            ttk.Checkbutton(cbar, text=name, variable=self.obstacle_on[name]).pack(side="left", padx=4)
        self.taught_label = ttk.Label(cbar, text="")
        self.taught_label.pack(side="left", padx=8)
        self.robot_label = ttk.Label(root, text="", padding=6, font=("Segoe UI", 12))
        self.robot_label.pack(fill="x")
        self.video.bind("<Button-3>", self.on_right_click)
        self.connect()                 # connect now so his red glow is on before you look for him

    # --- colors ---
    def _clicked_hsv(self, event):
        x, y = int(event.x / self.scale), int(event.y / self.scale)
        hsv = cv2.cvtColor(self.frame, cv2.COLOR_BGR2HSV)
        patch = hsv[max(0, y - 4):y + 5, max(0, x - 4):x + 5].reshape(-1, 3)
        return np.median(patch, axis=0).astype(int)

    def on_click(self, event):
        """Left-click teaches the color of whatever "Click teaches" is set to."""
        if self.frame is None:
            return
        what = self.teach.get() if hasattr(self, "teach") else "Lenny"
        if what == "Lenny":
            return super().on_click(event)
        if what == "Arthur":
            return self.on_right_click(event)
        h, s, v = self._clicked_hsv(event)
        lo = np.array([max(0, h - 12), max(50, s - 80), max(40, v - 80)])
        hi = np.array([min(179, h + 12), 255, 255])
        self.taught_obstacle = (lo, hi)
        self.taught_label.config(text="+ your clicked color")
        print(f"Obstacle color added from click: lo={lo.tolist()} hi={hi.tolist()}")

    def on_right_click(self, event):
        """Teach Arthur's color from a right-click on him."""
        if self.frame is None:
            return
        h, s, v = self._clicked_hsv(event)
        lo = np.array([max(0, h - 10), max(40, s - 80), max(80, v - 80)])
        hi = np.array([min(179, h + 10), 255, 255])
        self.arthur_bands = [(lo, hi)]
        print(f"Arthur's color set from click: lo={lo.tolist()} hi={hi.tolist()}")

    def reset_color(self):
        super().reset_color()
        self.arthur_bands = [(ARTHUR_LO, ARTHUR_HI), (ARTHUR_LO2, ARTHUR_HI2)]
        self.taught_obstacle = None
        self.taught_label.config(text="")

    # --- frame loop (runs on the Tk thread) ---
    def tick(self):
        ok, frame = self.cap.read() if self.cap else (False, None)
        if ok:
            self.frame = frame
            now = time.time()
            lenny, lmask = find_lenny(frame, self.lo, self.hi)
            arthur, amask = find_arthur(frame, self.arthur_bands)
            bands = [OBSTACLE_COLORS[n] for n, on in self.obstacle_on.items() if on.get()] \
                if hasattr(self, "obstacle_on") else []
            if self.taught_obstacle:
                bands.append(self.taught_obstacle)
            obstacles, omask = find_obstacles(frame, bands, [b for b in (arthur, lenny) if b])
            self.obstacle_mask = omask
            if lenny:
                self.seen["lenny"] = (*lenny, now)
            if arthur:
                self.seen["arthur"] = (*arthur, now)
            view = (cv2.cvtColor(lmask | amask | omask, cv2.COLOR_GRAY2BGR)
                    if self.show_mask.get() else frame.copy())
            cv2.drawContours(view, obstacles, -1, (255, 0, 0), 2)
            for name, blob, color in (("Lenny", lenny, (0, 255, 0)), ("Arthur", arthur, (0, 0, 255))):
                if blob:
                    x, y, r = blob
                    cv2.circle(view, (x, y), r, color, 3)
                    cv2.putText(view, name, (x - r, y - r - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            path = self.path
            if path and self.mode == "go":
                cv2.polylines(view, [np.array(path, np.int32)], False, (0, 255, 255), 2)
                for p in path[1:-1]:
                    cv2.circle(view, p, 4, (0, 255, 255), -1)
            self.status.config(text=f"Lenny: {'seen' if lenny else 'not seen'}     "
                                    f"Arthur: {'seen' if arthur else 'not seen'}     "
                                    f"Obstacles: {len(obstacles)}")
            self.show(view)
        if hasattr(self, "robot_label"):                 # not built yet on the very first frame
            self.robot_label.config(text=self.robot_status)
        self.root.after(15, self.tick)

    def fresh(self, name):
        s = self.seen[name]
        return s if s and time.time() - s[3] < LOST_SEC else None

    # --- robot (runs on its own thread so the window never freezes) ---
    def set_mode(self, mode):
        self.mode = mode

    def forget_calibration(self):
        self.cal = None
        self.robot_status = "Test moves will run again on the next 'Go find Lenny'."

    def connect(self):
        self.connect_btn.config(state="disabled")
        threading.Thread(target=self.robot_thread, daemon=True).start()

    def robot_thread(self):
        try:
            self.robot_status = f"Connecting to {af.BOLT_NAME} — shake him awake..."
            toy = af.find_named_bolt()
            with SpheroEduAPI(toy) as b:
                af.speed_up(toy)
                self.b = b
                self.lights_on()
                self.toy = toy
                self.robot_status = (f"Connected to {toy.name}, glowing red. Check he's circled "
                                     "in red, then press 'Go find Lenny'.")
                self.control_loop(toy)
                af.stop(toy)
        except Exception as e:
            self.robot_status = f"Robot error: {e}"
            self.root.after(0, lambda: self.connect_btn.config(state="normal"))

    def lights_on(self):
        """Matrix plus the small front and back LEDs, all solid red."""
        if getattr(self, "b", None) is None:
            return
        for led in (self.b.set_main_led, self.b.set_front_led, self.b.set_back_led):
            led(Color(255, 0, 0))

    def control_loop(self, toy):
        last_sent, sent_at = None, 0.0
        planned_at = 0.0
        lights_at = time.time()
        track = []                     # (time, x, y) of Arthur while driving
        steady_since = time.time()     # when the commanded heading last changed a lot
        while not self.quit.is_set():
            time.sleep(1 / CONTROL_HZ)
            if time.time() - lights_at > LED_REFRESH_SEC:
                try:
                    self.lights_on()
                except Exception as e:
                    print("light refresh failed:", e)
                lights_at = time.time()
            if self.mode != "go":
                if last_sent and last_sent[1]:
                    af.stop(toy, last_sent[0])
                    last_sent = (last_sent[0], 0)
                continue

            if self.cal is None:
                self.cal = self.calibrate(toy)
                if self.cal is None:
                    self.mode = "idle"
                    continue

            arthur, lenny = self.fresh("arthur"), self.fresh("lenny")
            if not arthur or not lenny:
                af.stop(toy, last_sent[0] if last_sent else 0)
                last_sent = None
                missing = " and ".join(n for n, v in (("Arthur", arthur), ("Lenny", lenny)) if not v)
                self.robot_status = f"Waiting — can't see {missing}."
                continue

            now = time.time()
            track = [p for p in track if now - p[0] < CHECK_WINDOW_SEC] + [(now, arthur[0], arthur[1])]
            arthur = self.predict(arthur, track)

            dx, dy = lenny[0] - arthur[0], lenny[1] - arthur[1]
            gap = math.hypot(dx, dy) - lenny[2] - arthur[2]
            if gap <= ARRIVE_GAP_PX:
                af.stop(toy, last_sent[0] if last_sent else 0)
                last_sent = None
                self.mode = "idle"
                self.path = None
                clip = say_random_line()
                self.robot_status = f"Found Lenny! Said: {clip}"
                continue

            if time.time() - planned_at > REPLAN_SEC or not self.path:
                mask = self.obstacle_mask
                self.path = (plan_path(mask, arthur[:2], lenny[:2], arthur[2]) if mask is not None
                             else [arthur[:2], lenny[:2]])
                planned_at = time.time()
                if self.path is None:
                    af.stop(toy, last_sent[0] if last_sent else 0)
                    last_sent = None
                    self.robot_status = "No way through to Lenny — the obstacles block every route."
                    continue
            # aim at the next corner of the route (the route always starts at Arthur)
            target = self.path[1] if len(self.path) > 1 else lenny[:2]
            tx, ty = target[0] - arthur[0], target[1] - arthur[1]

            # only judge once the camera (which lags by self.lag) shows the current heading
            if last_sent and last_sent[1] and now - steady_since > CHECK_AFTER_SEC + self.lag + CHECK_WINDOW_SEC:
                self.correct_direction(last_sent[0], track)

            offset, sign = self.cal
            heading = int(sign * (screen_angle(tx, ty) - offset)) % 360
            if last_sent is None or abs(wrap180(heading - last_sent[0])) > 20:
                steady_since = now
            speed = int(max(DRIVE_SPEED_MIN, min(DRIVE_SPEED_MAX, DRIVE_SPEED_MIN + 0.4 * gap)))
            changed = (last_sent is None or abs(wrap180(heading - last_sent[0])) > 5
                       or abs(speed - last_sent[1]) > 5)
            if changed or time.time() - sent_at > 0.5:
                af.drive(toy, heading, speed)
                last_sent, sent_at = (heading, speed), time.time()
            corners = max(0, len(self.path) - 2)
            self.robot_status = (f"Heading to Lenny... {gap:.0f} px to go"
                                 + (f", {corners} turn(s) around obstacles" if corners else ""))

    def predict(self, arthur, track):
        """The camera shows where Arthur was `self.lag` seconds ago. Guess where
        he is now by continuing his recent motion for that long."""
        if self.lag <= 0 or len(track) < 3 or track[-1][0] - track[0][0] < 0.2:
            return arthur
        (t0, x0, y0), (t1, x1, y1) = track[0], track[-1]
        ex, ey = (x1 - x0) / (t1 - t0) * self.lag, (y1 - y0) / (t1 - t0) * self.lag
        d = math.hypot(ex, ey)
        if d > MAX_PREDICT_PX:
            ex, ey = ex * MAX_PREDICT_PX / d, ey * MAX_PREDICT_PX / d
        return (int(x1 + ex), int(y1 + ey), arthur[2], arthur[3])

    def correct_direction(self, heading, track):
        """Arthur has been told `heading` for a while: check which way the camera
        actually sees him moving, and nudge the mapping toward the truth."""
        if len(track) < 3:
            return
        (_, x0, y0), (_, x1, y1) = track[0], track[-1]
        if math.hypot(x1 - x0, y1 - y0) < CHECK_MIN_MOVE_PX:
            return
        offset, sign = self.cal
        expected = offset + sign * heading
        error = wrap180(screen_angle(x1 - x0, y1 - y0) - expected)
        if abs(error) > 120:
            print(f"direction check: going the wrong way ({error:+.0f} deg) — flipping")
            self.robot_status = "He was going the wrong way — fixed the direction."
            self.cal = ((offset + error) % 360, sign)

    def wait_until_still(self):
        """Arthur's position once the camera shows him standing still (the
        camera picture can lag well behind the robot). None if not seen."""
        hist, t0 = [], time.time()
        while time.time() - t0 < STILL_TIMEOUT_SEC:
            a = self.fresh("arthur")
            if a:
                now = time.time()
                hist = [p for p in hist if now - p[0] <= STILL_SEC] + [(now, a[0], a[1])]
                if now - hist[0][0] >= STILL_SEC * 0.9 and all(
                        math.hypot(p[1] - a[0], p[2] - a[1]) < STILL_PX for p in hist):
                    return a
            time.sleep(0.05)
        return self.fresh("arthur")

    def test_move(self, toy, heading):
        """Drive briefly at `heading`; return the screen angle Arthur moved in, or None."""
        start = self.wait_until_still()
        if not start:
            return None
        sent = time.time()
        af.drive(toy, heading, CAL_SPEED)
        while time.time() - sent < CAL_SEC:              # time how long the camera takes to show him moving
            a = self.fresh("arthur")
            if a and math.hypot(a[0] - start[0], a[1] - start[1]) > 6:
                self.lag_samples.append(time.time() - sent - 0.15)   # ~0.15 s is the robot getting going
                break
            time.sleep(0.02)
        time.sleep(max(0.0, CAL_SEC - (time.time() - sent)))
        af.stop(toy, heading)
        time.sleep(0.3)
        end = self.wait_until_still()
        if not end or math.hypot(end[0] - start[0], end[1] - start[1]) < CAL_MIN_MOVE_PX:
            return None
        return screen_angle(end[0] - start[0], end[1] - start[1])

    def calibrate(self, toy):
        """Two short moves (heading 0, then 90) to learn how Arthur's headings
        map onto directions in the camera picture."""
        self.lag_samples = []
        self.robot_status = "Test move 1 of 2..."
        a0 = self.test_move(toy, 0)
        self.robot_status = "Test move 2 of 2..."
        a90 = self.test_move(toy, 90)
        if a0 is None or a90 is None:
            self.robot_status = ("Test moves failed: the camera didn't see Arthur move. "
                                 "Check he's circled in red, then press Go again.")
            return None
        turn = wrap180(a90 - a0)
        if not 40 <= abs(turn) <= 140:                    # should be about 90 one way or the other
            self.robot_status = (f"Test moves were unclear ({turn:.0f} deg apart, expected ~90). "
                                 "Give Arthur more room and press Go again.")
            return None
        sign = 1 if turn > 0 else -1                      # -1 = the picture is mirrored
        if self.lag_samples:
            self.lag = min(1.0, max(0.0, sum(self.lag_samples) / len(self.lag_samples)))
        print(f"camera delay about {self.lag * 1000:.0f} ms (samples {[round(x, 2) for x in self.lag_samples]})")
        print(f"calibrated: heading 0 moves toward screen angle {a0:.0f}, "
              f"{'normal' if sign > 0 else 'mirrored'} picture")
        return a0, sign

    def close(self):
        self.quit.set()
        time.sleep(0.3)
        super().close()


if __name__ == "__main__":
    root = tk.Tk()
    ArthurFindsLenny(root)
    root.mainloop()
