"""Arthur follows your face.

A camera sits just behind Arthur, looking the same way he faces (toward
you). The camera is low, so it mostly sees your legs. MediaPipe finds your
knees and ankles in the picture:

  - Gaze: Arthur turns in place to face you. Move left or right and he
    turns to keep looking at you.
  - Honor (like RDR2's honor meter), -100 .. +100. You start with full honor
    (+100). Irritating him costs honor:
      antagonize gesture (bear stance, fist into palm, boxer's guard): -35,
                         he backs off a step and insults you
      petting him (light sensor on top):                           -20,
                         he grumbles and shakes his head
    "Reset honor" in the window puts it back to +100.
  - Proxemics, set by your honor: how long your shins (knee to ankle) look
    in the picture tells how close you are. If your ankles are out of view,
    your thighs (hip to knee) are used instead.
      high honor:  "nice day, huh", comes in close
      neutral:     "hello there", comes to a polite talking distance
      low honor:   an insult, then backs away to keep his distance
    At any honor, get too close and he backs off a step.

Setup:
  1. Shake Arthur awake, run this, wait for "Connected".
  2. Put Arthur in front of the camera, facing you (same way the camera
     looks), and press "Set forward".
  3. Pick the camera in the drop-down. Move around.
  If he turns the wrong way, tick "Flip left/right".

Run from src/:   python arthur_follow_face.py
"""
import ctypes
import itertools
import math
import os
import threading
import random
import time
import tkinter as tk
from tkinter import ttk
import base64

import cv2
import numpy as np
import mediapipe as mp

import arthur_fast as af                     # must come before any spherov2 import
from types import SimpleNamespace
from arthur_perception import is_antagonize, punch_ready, is_boxer_guard
from arthur_annoyed import PetDetector, PET_CHANGE
from arthur_finds_lenny import say as say_voice
from spherov2.sphero_edu import SpheroEduAPI
from spherov2.types import Color
from lenny_finder import working_cameras, parse_source

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POSE_MODEL_PATH = os.path.join(BASE_DIR, "pose_landmarker_lite.task")
AUDIO = os.path.join(BASE_DIR, "audio")
HIGH_HONOR_CLIP = os.path.join(AUDIO, "nice-day-huh.mp3")
NEUTRAL_CLIP = os.path.join(AUDIO, "hello-there.mp3")
LOW_HONOR_CLIPS = [os.path.join(AUDIO, "who-let-this-idiot-run-free.mp3"),
                   os.path.join(AUDIO, "-most-folk-wouldn-t-guess-you-were-a-moron.mp3")]

HAND_MODEL_PATH = os.path.join(BASE_DIR, "hand_landmarker.task")
ANNOYED_LINES = ["you-re-annoying-me.mp3", "mind-your-own-business.mp3",
                 "this-is-not-what-i-want-to-deal-with-right-now-okay.mp3"]   # in ~/Downloads/arthur_voice

# Honor, -100 .. +100
HONOR_START = 100                 # you start with full honor
HIGH_HONOR, LOW_HONOR = 40, -30   # thresholds for the greeting and for keeping away
ANTAGONIZE_LOSS = 35              # 100 -> 65 -> 30 (neutral) -> -5 -> -40 (low)
PET_LOSS = 20
ANTAGONIZE_FRAMES = 4             # the pose must hold this many frames in a row
ANTAGONIZE_COOLDOWN_SEC = 4.0     # one honor hit per antagonize, not one per frame
STILL_FOR_PET_SEC = 1.0           # only trust the light sensor when he hasn't moved for this long

CAMERA_FOV_DEG = 60          # horizontal field of view of the camera (adjustable in the window)
SMOOTHING = 0.35             # 0..1, higher = follows faster but twitchier
DEADBAND_DEG = 4             # don't bother turning for less than this
TURN_EVERY_SEC = 0.12
LOST_SEC = 1.5               # face gone this long -> look straight ahead again
GREET_AFTER_GONE_SEC = 4.0   # say hello when you reappear after this long

# Distance = leg length (knee to ankle, as a fraction of the picture height).
# The window shows the number live: stand where you want each distance and
# copy what it shows into these.
CLOSE_FRAC = 0.45            # legs longer than this in the picture = too close
# how close he comes, by honor: legs look 22% of the picture tall at honor
# -100, up to 36% at +100 (bigger = closer)
COMFORT_LOW, COMFORT_HIGH = 0.22, 0.36
MIN_VISIBILITY = 0.5         # ignore landmarks MediaPipe isn't sure about
STEP_SPEED, STEP_SEC = 50, 0.45
STEP_COOLDOWN_SEC = 1.5
MAX_STEPS = 3                # never more than this many steps toward you from the start
MAX_BACK_STEPS = 2           # ... or away from you
DISPLAY_W = 640

PL = mp.tasks.vision.PoseLandmark
_mci = ctypes.windll.winmm
_alias = itertools.cycle(range(3))


def say(path):
    if not os.path.exists(path):
        print("(missing clip:", path, ")")
        return
    a = f"face{next(_alias)}"
    _mci.mciSendStringW(f"close {a}", None, 0, None)
    _mci.mciSendStringW(f'open "{path}" type mpegvideo alias {a}', None, 0, None)
    _mci.mciSendStringW(f"play {a}", None, 0, None)


def legs(lm, w, h):
    """Find the person by their legs. Returns (angle_frac, size, segments, center_px, part)
    or None. angle_frac is -0.5..+0.5 across the picture (times the view angle =
    degrees); size is the average leg segment length as a fraction of the picture
    height. Uses shins (knee-ankle); falls back to thighs (hip-knee)."""
    def seen(i):
        return getattr(lm[i], "visibility", 1.0) >= MIN_VISIBILITY

    def px(i):
        return int(lm[i].x * w), int(lm[i].y * h)

    for part, pairs in (("shins", [(PL.LEFT_KNEE, PL.LEFT_ANKLE), (PL.RIGHT_KNEE, PL.RIGHT_ANKLE)]),
                        ("thighs", [(PL.LEFT_HIP, PL.LEFT_KNEE), (PL.RIGHT_HIP, PL.RIGHT_KNEE)])):
        segs = [(px(a.value), px(b.value)) for a, b in pairs if seen(a.value) and seen(b.value)]
        if segs:
            size = sum(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in segs) / len(segs) / h
            xs = [p[0] for seg in segs for p in seg]
            ys = [p[1] for seg in segs for p in seg]
            center = (int(sum(xs) / len(xs)), int(sum(ys) / len(ys)))
            return center[0] / w - 0.5, size, segs, center, part
    return None


def honor_word(h):
    return "high honor" if h >= HIGH_HONOR else "low honor" if h < LOW_HONOR else "neutral"


def comfort_frac(h):
    """How long your legs should look when Arthur is at his preferred distance."""
    return COMFORT_LOW + (COMFORT_HIGH - COMFORT_LOW) * (h + 100) / 200


class FollowFace:
    def __init__(self, root):
        self.root = root
        self.cap = None
        self.quit = threading.Event()
        self.toy = self.b = None
        # shared with the robot thread (plain values only)
        self.face = None             # (angle_deg, leg_frac, time) -- the person, found by their legs
        self.last_face_time = 0.0
        self.opts = {"gaze": True, "distance": True, "flip": False, "fov": CAMERA_FOV_DEG}
        self.status = "Connecting to Arthur — shake him awake..."
        self.recenter = False
        self.honor = HONOR_START

        self.pose = mp.tasks.vision.PoseLandmarker.create_from_options(
            mp.tasks.vision.PoseLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=POSE_MODEL_PATH),
                running_mode=mp.tasks.vision.RunningMode.VIDEO, num_poses=1,
                min_pose_detection_confidence=0.5, min_tracking_confidence=0.5))
        self.hands = mp.tasks.vision.HandLandmarker.create_from_options(
            mp.tasks.vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=HAND_MODEL_PATH),
                running_mode=mp.tasks.vision.RunningMode.VIDEO, num_hands=2,
                min_hand_detection_confidence=0.5, min_tracking_confidence=0.5))
        self.t0 = time.time()
        self.antagonize_frames = 0
        self.antagonize_at = 0.0
        self.pending = []            # events for the robot thread: "antagonize"
        self.light = None

        root.title("Arthur follows your face")
        bar = ttk.Frame(root, padding=6)
        bar.pack(fill="x")
        ttk.Label(bar, text="Camera:").pack(side="left")
        self.camera_box = ttk.Combobox(bar, width=34)
        self.camera_box.pack(side="left", padx=4)
        self.camera_box.bind("<<ComboboxSelected>>", lambda e: self.open_camera())
        self.camera_box.bind("<Return>", lambda e: self.open_camera())
        ttk.Button(bar, text="Refresh list", command=self.refresh_cameras).pack(side="left")
        ttk.Button(bar, text="Set forward (Arthur facing you)",
                   command=lambda: setattr(self, "recenter", True)).pack(side="left", padx=8)

        bar2 = ttk.Frame(root, padding=(6, 0, 6, 6))
        bar2.pack(fill="x")
        self.v_gaze = tk.BooleanVar(value=True)
        self.v_dist = tk.BooleanVar(value=True)
        self.v_flip = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar2, text="Follow with gaze", variable=self.v_gaze).pack(side="left")
        ttk.Checkbutton(bar2, text="Proxemics (come close / back off)", variable=self.v_dist).pack(side="left", padx=8)
        ttk.Checkbutton(bar2, text="Flip left/right", variable=self.v_flip).pack(side="left")
        ttk.Label(bar2, text="   Camera view angle:").pack(side="left")
        self.v_fov = tk.DoubleVar(value=CAMERA_FOV_DEG)
        ttk.Scale(bar2, from_=40, to=100, variable=self.v_fov, length=140).pack(side="left")
        self.fov_label = ttk.Label(bar2, text="")
        self.fov_label.pack(side="left", padx=4)

        hbar = ttk.Frame(root, padding=(6, 0, 6, 6))
        hbar.pack(fill="x")
        ttk.Label(hbar, text="Honor:").pack(side="left")
        self.honor_bar = ttk.Progressbar(hbar, length=260, maximum=200)
        self.honor_bar.pack(side="left", padx=6)
        self.honor_label = ttk.Label(hbar, text="", width=24)
        self.honor_label.pack(side="left")
        ttk.Button(hbar, text="Reset honor", command=lambda: setattr(self, "honor", HONOR_START)).pack(side="left")

        self.video = tk.Label(root, bg="black")
        self.video.pack()
        self.status_label = ttk.Label(root, text="", padding=6, font=("Segoe UI", 12))
        self.status_label.pack(fill="x")

        root.protocol("WM_DELETE_WINDOW", self.close)
        self.refresh_cameras()
        threading.Thread(target=self.robot_thread, daemon=True).start()
        self.tick()

    # --- camera ---
    def refresh_cameras(self):
        cams = working_cameras()
        self.camera_box["values"] = cams
        if cams and not self.camera_box.get():
            self.camera_box.set(cams[0])
            self.open_camera()

    def open_camera(self):
        if self.cap:
            self.cap.release()
        self.cap = cv2.VideoCapture(parse_source(self.camera_box.get()))
        if not self.cap.isOpened():
            self.cap = None
            self.status = "Couldn't open that camera."

    # --- frame loop (Tk thread) ---
    def tick(self):
        self.opts = {"gaze": self.v_gaze.get(), "distance": self.v_dist.get(),
                     "flip": self.v_flip.get(), "fov": self.v_fov.get()}
        self.fov_label.config(text=f"{self.opts['fov']:.0f}°")
        ok, frame = self.cap.read() if self.cap else (False, None)
        if ok:
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            ts = int((time.time() - self.t0) * 1000)
            res = self.pose.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
            view = frame.copy()
            self.check_antagonize(rgb, res, ts, view)
            if res.pose_landmarks:
                found = legs(res.pose_landmarks[0], w, h)
                if found:
                    angle, size, segments, center, part = found
                    angle *= self.opts["fov"]
                    self.face = (angle, size, time.time())
                    self.last_face_time = time.time()
                    for a, b in segments:
                        cv2.line(view, a, b, (0, 200, 255), 4)
                        cv2.circle(view, a, 7, (0, 255, 0), -1)
                        cv2.circle(view, b, 7, (0, 255, 0), -1)
                    cv2.drawMarker(view, center, (0, 255, 0), cv2.MARKER_CROSS, 30, 3)
                    cv2.putText(view, f"{angle:+.0f} deg   {part} {size * 100:.0f}% of picture",
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.line(view, (w // 2, 0), (w // 2, h), (120, 120, 120), 1)       # straight ahead
            scale = DISPLAY_W / w
            view = cv2.resize(view, (DISPLAY_W, int(h * scale)))
            self._photo = tk.PhotoImage(data=base64.b64encode(cv2.imencode(".png", view)[1].tobytes()))
            self.video.config(image=self._photo)
        self.status_label.config(text=self.status)
        self.honor_bar["value"] = self.honor + 100
        self.honor_label.config(text=f"{self.honor:+d}  ({honor_word(self.honor)})")
        self.root.after(15, self.tick)

    def check_antagonize(self, rgb, res, ts, view):
        """Antagonize gestures, same rules as the Pluto/Arthur gesture scripts:
        bear stance (pose), right fist into open left palm, or boxer's guard (hands)."""
        pose = res.pose_landmarks[0] if res.pose_landmarks else None
        # hand model: the gesture code expects a mirrored (selfie) picture, so run
        # it on a flipped copy and flip the x back afterwards
        hres = self.hands.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb[:, ::-1])), ts)
        hands = []
        for lm, handed in zip(hres.hand_landmarks, hres.handedness):
            real = "Right" if handed[0].category_name == "Left" else "Left"
            hands.append((real, [SimpleNamespace(x=1 - p.x, y=p.y, z=p.z) for p in lm]))
        upper_seen = pose is not None and all(
            getattr(pose[i.value], "visibility", 1.0) >= MIN_VISIBILITY
            for i in (PL.LEFT_SHOULDER, PL.RIGHT_SHOULDER, PL.LEFT_WRIST, PL.RIGHT_WRIST))
        bear = upper_seen and is_antagonize(pose)
        hit = bear or punch_ready(hands) or (upper_seen and is_boxer_guard(hands, pose))
        self.antagonize_frames = self.antagonize_frames + 1 if hit else 0
        now = time.time()
        if self.antagonize_frames >= ANTAGONIZE_FRAMES and now - self.antagonize_at > ANTAGONIZE_COOLDOWN_SEC:
            self.antagonize_at = now
            self.pending.append("antagonize")
        if hit:
            cv2.putText(view, "ANTAGONIZE", (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

    def lose_honor(self, amount, why):
        before = self.honor
        self.honor = max(-100, self.honor - amount)
        print(f"[{time.strftime('%H:%M:%S')}] {why}: honor {before:+d} -> {self.honor:+d}")

    def read_light(self, b):
        try:
            v = b.get_luminosity()
            if isinstance(v, dict):
                v = next(iter(v.values()))
            return None if v is None else float(v)
        except Exception:
            return None

    # --- robot (own thread) ---
    def robot_thread(self):
        try:
            toy = af.find_named_bolt()
            with SpheroEduAPI(toy) as b:
                af.speed_up(toy)
                af.stream_sensors(toy, ("ambient_light",), 150)
                for led in (b.set_main_led, b.set_front_led, b.set_back_led):
                    led(Color(255, 120, 0))
                self.toy, self.b = toy, b
                self.status = (f"Connected to {toy.name}. Face Arthur toward you, "
                               "then press 'Set forward'.")
                self.follow_loop(toy, b)
                af.stop(toy)
        except Exception as e:
            self.status = f"Robot error: {e}"

    def follow_loop(self, toy, b):
        smoothed = 0.0
        sent_heading, sent_at = None, 0.0
        steps, step_at = 0, 0.0
        gone_since = time.time()
        greeted = False
        pets = PetDetector()
        pet_count = 0
        moved_at = time.time()
        while not self.quit.is_set():
            time.sleep(0.05)
            now = time.time()
            if self.recenter:
                self.recenter = False
                b.reset_aim()                         # the way he faces now = heading 0
                smoothed, sent_heading, steps = 0.0, None, 0
                self.status = "Forward set. Arthur is following your face."
                continue
            # --- honor events ---
            if self.pending:
                self.pending.clear()
                self.lose_honor(ANTAGONIZE_LOSS, "antagonize gesture")
                say(random.choice(LOW_HONOR_CLIPS))
                hd = sent_heading or 0
                af.drive(toy, hd, -STEP_SPEED)              # back off a step, still facing you
                time.sleep(STEP_SEC)
                af.stop(toy, hd)
                steps -= 1
                step_at = moved_at = time.time()
                pets.reset()
                continue
            self.light = self.read_light(b)
            if self.light is not None and now - moved_at > STILL_FOR_PET_SEC:
                petted, _ = pets.update(self.light, PET_CHANGE)
                if petted:
                    self.lose_honor(PET_LOSS, "petted")
                    line = ANNOYED_LINES[min(pet_count, len(ANNOYED_LINES) - 1)]
                    pet_count += 1
                    self.status = "ANNOYED — " + line.replace("-", " ").replace(".mp3", "")
                    length = say_voice(line)
                    hd = sent_heading or 0
                    t_shake = time.time()
                    for _ in range(2):                          # shake his head
                        for d in (35, -35):
                            af.drive(toy, (hd + d) % 360, 0)
                            time.sleep(0.2)
                    af.drive(toy, hd, 0)
                    time.sleep(max(0.0, (length or 0) - (time.time() - t_shake)) + 0.5)
                    moved_at = time.time()
                    pets.reset()
                    continue

            face = self.face
            seen = face is not None and now - face[2] < LOST_SEC
            if not seen:
                if now - self.last_face_time > LOST_SEC and sent_heading not in (None, 0):
                    smoothed = 0.0                    # nobody there: look straight ahead
                    af.drive(toy, 0, 0)
                    sent_heading = 0
                if greeted and now - self.last_face_time > GREET_AFTER_GONE_SEC:
                    greeted = False                   # next appearance gets a hello
                self.status = "Looking for a face..."
                continue

            if not greeted:                          # you just showed up: greet by your honor
                clip = (HIGH_HONOR_CLIP if self.honor >= HIGH_HONOR else
                        random.choice(LOW_HONOR_CLIPS) if self.honor < LOW_HONOR else NEUTRAL_CLIP)
                say(clip)
                print(f"[{time.strftime('%H:%M:%S')}] person appeared, honor {self.honor:+d} -> {os.path.basename(clip)}")
                greeted = True

            angle, size = face[0], face[1]
            if self.opts["flip"]:
                angle = -angle
            smoothed += SMOOTHING * (angle - smoothed)
            heading = int(round(smoothed)) % 360
            if self.opts["gaze"] and now - sent_at > TURN_EVERY_SEC and (
                    sent_heading is None or abs((heading - sent_heading + 180) % 360 - 180) >= DEADBAND_DEG):
                if sent_heading is None or abs((heading - sent_heading + 180) % 360 - 180) > 10:
                    moved_at = now                    # big turn: don't trust the light sensor yet
                af.drive(toy, heading, 0)             # speed 0: turn in place
                sent_heading, sent_at = heading, now

            doing = "looking at you"
            if self.opts["distance"] and now - step_at > STEP_COOLDOWN_SEC:
                move = 0
                if size > CLOSE_FRAC and steps > -MAX_BACK_STEPS:
                    move, doing = -1, "you're too close, backing off"
                elif self.honor < LOW_HONOR and steps > -MAX_BACK_STEPS:
                    move, doing = -1, "doesn't trust you, keeping his distance"
                elif self.honor >= LOW_HONOR and size < comfort_frac(self.honor) - 0.03 and steps < MAX_STEPS:
                    move, doing = +1, "coming closer to talk"
                elif self.honor >= LOW_HONOR and size > comfort_frac(self.honor) + 0.05 and steps > -MAX_BACK_STEPS:
                    move, doing = -1, "a little too close for his liking"
                if move:
                    af.drive(toy, heading, move * STEP_SPEED)   # negative = back away, still facing you
                    time.sleep(STEP_SEC)
                    af.stop(toy, heading)
                    steps += move
                    step_at = moved_at = time.time()
            self.status = (f"Arthur ({honor_word(self.honor)}) is {doing}: facing {smoothed:+.0f}°"
                           + (f", {steps:+d} step(s) toward you" if self.opts["distance"] else ""))

    def close(self):
        self.quit.set()
        time.sleep(0.3)
        if self.cap:
            self.cap.release()
        self.pose.close()
        self.hands.close()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    FollowFace(root)
    root.mainloop()
