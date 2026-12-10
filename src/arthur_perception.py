"""Arthur's eyes: webcam gesture recognition on a background thread.

MediaPipe Pose + Hand Landmarkers (Tasks API) recognize six gestures in two
moods — the detection code is unchanged from pluto_final.py:
  greet       — hello wave, two-hand peace sign, or thumbs up
  antagonize  — bear stance, right fist into open left palm, or boxer's guard

Perception runs its own thread (camera -> mediapipe -> window) and exposes the
latest results to the state machine:
  pop_gesture()        newest recognized gesture event, consumed once
  seconds_since_person how long since a body was last in view
  pop_events()         keyboard test inputs (bump / shake), see KEYS below
  pop_key()            other one-shot keys (x = recalibrate, Esc = quit)

Keyboard test inputs work in every mode (handy for testing transitions without
acting them out); with use_camera=False they're the only input:
  g = greet   a = antagonize   b = bump   k = shake   p = toggle person in view
"""
import time
import threading
from collections import deque

import cv2
import numpy as np
import mediapipe as mp

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode
PL = mp.tasks.vision.PoseLandmark

ANTAGONIZE_STREAK = 4        # consecutive frames required before a held pose counts (debounce)
PEACE_STREAK = 4
PUNCH_STREAK = 4
WAVE_HISTORY_SEC = 1.2       # how far back the wave detector looks
WAVE_MIN_REVERSALS = 3       # direction changes required to call it a "wave" not a raise
WAVE_MIN_AMPLITUDE = 0.35    # side-to-side travel, as a fraction of shoulder width
PUNCH_MAX_DIST = 2.2         # fist-to-palm distance allowed, as a multiple of hand size

BONES = [(PL.LEFT_SHOULDER.value, PL.RIGHT_SHOULDER.value),
         (PL.LEFT_SHOULDER.value, PL.LEFT_ELBOW.value), (PL.LEFT_ELBOW.value, PL.LEFT_WRIST.value),
         (PL.RIGHT_SHOULDER.value, PL.RIGHT_ELBOW.value), (PL.RIGHT_ELBOW.value, PL.RIGHT_WRIST.value)]

WRIST = 0
FINGERS = {"index": (5, 6, 8), "middle": (9, 10, 12), "ring": (13, 14, 16), "pinky": (17, 18, 20)}
HAND_BONES = [(WRIST, mcp) for mcp, _, _ in FINGERS.values()] + \
             [(mcp, pip) for mcp, pip, _ in FINGERS.values()] + \
             [(pip, tip) for _, pip, tip in FINGERS.values()]


# ----------------------------------------------------------------------------
# Gesture detection (from pluto_final.py)
# ----------------------------------------------------------------------------
def xy(landmarks, idx):
    p = landmarks[idx]
    return np.array([p.x, p.y])


def is_antagonize(landmarks):
    """Bear-attack stance: both arms raised, elbows out, wrists spread wide."""
    ls, rs = xy(landmarks, PL.LEFT_SHOULDER.value), xy(landmarks, PL.RIGHT_SHOULDER.value)
    le, re = xy(landmarks, PL.LEFT_ELBOW.value), xy(landmarks, PL.RIGHT_ELBOW.value)
    lw, rw = xy(landmarks, PL.LEFT_WRIST.value), xy(landmarks, PL.RIGHT_WRIST.value)
    shoulder_width = np.linalg.norm(ls - rs) + 1e-6
    hands_up = lw[1] < ls[1] and rw[1] < rs[1]
    elbows_up = le[1] < ls[1] + 0.05 and re[1] < rs[1] + 0.05
    spread_wide = abs(lw[0] - rw[0]) > shoulder_width * 1.3
    return hands_up and elbows_up and spread_wide


def raised_hand(landmarks):
    ls, rs = xy(landmarks, PL.LEFT_SHOULDER.value), xy(landmarks, PL.RIGHT_SHOULDER.value)
    lw, rw = xy(landmarks, PL.LEFT_WRIST.value), xy(landmarks, PL.RIGHT_WRIST.value)
    shoulder_width = np.linalg.norm(ls - rs) + 1e-6
    left_up, right_up = lw[1] < ls[1] - 0.03, rw[1] < rs[1] - 0.03
    if left_up and not right_up: return lw, shoulder_width
    if right_up and not left_up: return rw, shoulder_width
    return None


def finger_extended(landmarks, mcp, pip, tip):
    w = xy(landmarks, WRIST)
    return np.linalg.norm(xy(landmarks, tip) - w) > np.linalg.norm(xy(landmarks, pip) - w) * 1.15


def is_peace_hand(landmarks):
    ext = {n: finger_extended(landmarks, mcp, pip, tip) for n, (mcp, pip, tip) in FINGERS.items()}
    return ext["index"] and ext["middle"] and not ext["ring"] and not ext["pinky"]


THUMB_MCP, THUMB_IP, THUMB_TIP = 2, 3, 4

def is_thumbs_up(landmarks):
    fingers_folded = not any(finger_extended(landmarks, mcp, pip, tip) for mcp, pip, tip in FINGERS.values())
    thumb_extended = finger_extended(landmarks, THUMB_MCP, THUMB_IP, THUMB_TIP)
    thumb_up = xy(landmarks, THUMB_TIP)[1] < xy(landmarks, THUMB_MCP)[1] - 0.05
    return fingers_folded and thumb_extended and thumb_up


def any_thumbs_up(hands):
    return any(is_thumbs_up(lm) for _, lm in hands)


def is_fist_hand(landmarks):
    return not any(finger_extended(landmarks, mcp, pip, tip) for mcp, pip, tip in FINGERS.values())


def is_open_palm_hand(landmarks):
    return all(finger_extended(landmarks, mcp, pip, tip) for mcp, pip, tip in FINGERS.values())


def palm_center(landmarks):
    idx = [WRIST] + [mcp for mcp, _, _ in FINGERS.values()]
    return np.mean([xy(landmarks, i) for i in idx], axis=0)


def hand_size(landmarks):
    return np.linalg.norm(xy(landmarks, FINGERS["middle"][0]) - xy(landmarks, WRIST)) + 1e-6


def both_hands_peace(hands):
    return len(hands) >= 2 and all(is_peace_hand(lm) for _, lm in hands)


def punch_ready(hands):
    right = next((lm for side, lm in hands if side == "Right" and is_fist_hand(lm)), None)
    left = next((lm for side, lm in hands if side == "Left" and is_open_palm_hand(lm)), None)
    if right is None or left is None: return False
    dist = np.linalg.norm(palm_center(right) - palm_center(left))
    size = (hand_size(right) + hand_size(left)) / 2
    return dist < size * PUNCH_MAX_DIST


def is_boxer_guard(hands, pose_landmarks):
    if pose_landmarks is None: return False
    fists = [lm for _, lm in hands if is_fist_hand(lm)]
    if len(fists) < 2: return False
    nose = xy(pose_landmarks, PL.NOSE.value)
    ls, rs = xy(pose_landmarks, PL.LEFT_SHOULDER.value), xy(pose_landmarks, PL.RIGHT_SHOULDER.value)
    shoulder_width = np.linalg.norm(ls - rs) + 1e-6
    shoulder_y = max(ls[1], rs[1])
    near_face = all(np.linalg.norm(palm_center(f) - nose) < shoulder_width * 1.3 for f in fists)
    raised = all(palm_center(f)[1] < shoulder_y + 0.05 for f in fists)
    return near_face and raised


class WaveDetector:
    def __init__(self):
        self.hist = deque()

    def update(self, hand):
        now = time.time()
        if hand is None:
            self.hist.clear(); return False
        wrist_xy, shoulder_width = hand
        self.hist.append((now, wrist_xy[0] / shoulder_width))
        while self.hist and now - self.hist[0][0] > WAVE_HISTORY_SEC:
            self.hist.popleft()
        if len(self.hist) < 6: return False
        xs = [x for _, x in self.hist]
        reversals, direction = 0, 0
        for i in range(1, len(xs)):
            d = xs[i] - xs[i - 1]
            if abs(d) < 1e-3: continue
            nd = 1 if d > 0 else -1
            if direction and nd != direction: reversals += 1
            direction = nd
        amplitude = max(xs) - min(xs)
        return reversals >= WAVE_MIN_REVERSALS and amplitude >= WAVE_MIN_AMPLITUDE


def draw_skeleton(frame, landmarks, w, h):
    pts = {i: (int(landmarks[i].x * w), int(landmarks[i].y * h))
           for i in {a for bone in BONES for a in bone}}
    for a, b in BONES:
        cv2.line(frame, pts[a], pts[b], (0, 255, 255), 3)
    for p in pts.values():
        cv2.circle(frame, p, 6, (0, 140, 255), -1)


def draw_hand(frame, landmarks, side, w, h):
    pts = {i: (int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in range(21)}
    for a, b in HAND_BONES:
        cv2.line(frame, pts[a], pts[b], (255, 200, 0), 2)
    for p in pts.values():
        cv2.circle(frame, p, 3, (255, 120, 0), -1)
    cv2.putText(frame, side[0], pts[WRIST], cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


# ----------------------------------------------------------------------------
# Perception thread
# ----------------------------------------------------------------------------
class Perception:
    def __init__(self, pose_model, hand_model, use_camera=True, window="Arthur", camera_index=0):
        self.pose_model, self.hand_model = pose_model, hand_model
        self.use_camera = use_camera
        self.camera_index = camera_index
        self.window = window
        self._lock = threading.Lock()
        self._gesture = None                 # (gesture, reason) waiting to be consumed
        self._events = deque()               # "bump" / "shake" from the keyboard
        self._keys = deque()                 # other one-shot keys for the main loop
        self._muted_until = 0.0
        self._person_seen = time.time() if not use_camera else 0.0
        self._sim_person = True              # 'p' toggles this in no-camera mode
        self._status = ["starting...", ""]   # two overlay lines set by the state machine
        self._map = None                     # A* map image, shown in its own window
        self.ready = threading.Event()
        self.stopped = threading.Event()
        self.error = None

    # --- read by the state machine ---
    def pop_gesture(self):
        with self._lock:
            g, self._gesture = self._gesture, None
            return g

    def pop_events(self):
        with self._lock:
            ev = list(self._events)
            self._events.clear()
            return ev

    def pop_key(self):
        with self._lock:
            return self._keys.popleft() if self._keys else None

    def seconds_since_person(self):
        if not self.use_camera:
            return 0.0 if self._sim_person else 999.0
        return time.time() - self._person_seen

    def mute(self, seconds):
        """Ignore new gestures for a while (e.g. while Arthur is talking), and
        drop any gesture already waiting."""
        with self._lock:
            self._muted_until = max(self._muted_until, time.time() + seconds)
            self._gesture = None

    def set_status(self, line1, line2=""):
        self._status = [line1, line2]

    def set_map(self, img):
        """Show an image in the 'Arthur map' window (drawn on this thread,
        since OpenCV windows must all live on one thread)."""
        self._map = img

    def _show_map(self):
        if self._map is not None:
            cv2.imshow(self.window + " map", self._map)

    # --- thread ---
    def start(self):
        threading.Thread(target=self._run, daemon=True).start()
        self.ready.wait(30)
        if self.error:
            raise self.error

    def stop(self):
        self.stopped.set()

    def _emit(self, gesture, reason):
        with self._lock:
            if time.time() >= self._muted_until:
                self._gesture = (gesture, reason)

    def _handle_key(self, k):
        if k == 255:
            return
        ch = chr(k).lower() if k < 128 else ""
        if ch == "g":
            self._emit("greet", "key g")
        elif ch == "a":
            self._emit("antagonize", "key a")
        elif ch == "b":
            with self._lock: self._events.append("bump")
        elif ch == "k":
            with self._lock: self._events.append("shake")
        elif ch == "p" and not self.use_camera:
            self._sim_person = not self._sim_person
        else:
            with self._lock: self._keys.append(k)

    def _draw_status(self, frame):
        h = frame.shape[0]
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 70), (0, 0, 0), -1)
        cv2.putText(frame, self._status[0], (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 220, 255), 2)
        cv2.putText(frame, self._status[1], (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)
        cv2.putText(frame, "test keys: g=greet a=antagonize b=bump k=shake"
                    + ("" if self.use_camera else " p=person") + "   x=recalibrate  Esc=quit",
                    (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

    def _run(self):
        try:
            if self.use_camera:
                self._run_camera()
            else:
                self._run_keyboard_only()
        except Exception as e:
            self.error = e
            self.ready.set()
        finally:
            self.stopped.set()
            cv2.destroyAllWindows()

    def _run_keyboard_only(self):
        self.ready.set()
        while not self.stopped.is_set():
            frame = np.zeros((300, 760, 3), np.uint8)
            person = "person in view" if self._sim_person else "NO person in view"
            cv2.putText(frame, f"(no camera)  {person}", (10, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
            self._draw_status(frame)
            cv2.imshow(self.window, frame)
            self._show_map()
            self._handle_key(cv2.waitKey(30) & 0xFF)

    def _run_camera(self):
        cap = open_camera(self.camera_index)
        pose_lm = PoseLandmarker.create_from_options(PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=self.pose_model),
            running_mode=VisionRunningMode.VIDEO, num_poses=1,
            min_pose_detection_confidence=0.5, min_tracking_confidence=0.5))
        hand_lm = HandLandmarker.create_from_options(HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=self.hand_model),
            running_mode=VisionRunningMode.VIDEO, num_hands=2,
            min_hand_detection_confidence=0.5, min_tracking_confidence=0.5))
        waver = WaveDetector()
        antagonize_streak = peace_streak = punch_streak = thumbs_streak = boxer_streak = 0
        last_gesture = None
        t0 = time.time()
        self.ready.set()
        try:
            while not self.stopped.is_set():
                ok, frame = cap.read()
                if not ok:
                    break
                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ts = int((time.time() - t0) * 1000)
                pose_result = pose_lm.detect_for_video(mp_image, ts)
                hand_result = hand_lm.detect_for_video(mp_image, ts)

                # frame was mirrored for display, so mediapipe's Left/Right (based
                # on the mirrored image) is the opposite of the person's real hand
                hands = []
                for lm, handed in zip(hand_result.hand_landmarks, hand_result.handedness):
                    real_side = "Right" if handed[0].category_name == "Left" else "Left"
                    hands.append((real_side, lm))
                    draw_hand(frame, lm, real_side, w, h)

                bear_pose = wave = False
                landmarks = None
                if pose_result.pose_landmarks:
                    landmarks = pose_result.pose_landmarks[0]
                    self._person_seen = time.time()
                    draw_skeleton(frame, landmarks, w, h)
                    bear_pose = is_antagonize(landmarks)
                    wave = waver.update(None if bear_pose else raised_hand(landmarks))
                else:
                    waver.update(None)

                punch = punch_ready(hands)
                peace = both_hands_peace(hands)
                thumbs = any_thumbs_up(hands)
                boxer = is_boxer_guard(hands, landmarks)

                antagonize_streak = antagonize_streak + 1 if (bear_pose or punch or boxer) else 0
                peace_streak = peace_streak + 1 if peace else 0
                punch_streak = punch_streak + 1 if punch else 0
                thumbs_streak = thumbs_streak + 1 if thumbs else 0
                boxer_streak = boxer_streak + 1 if boxer else 0

                gesture, reason = None, None
                if antagonize_streak >= ANTAGONIZE_STREAK:
                    gesture = "antagonize"
                    if punch_streak >= PUNCH_STREAK: reason = "fist into palm"
                    elif boxer_streak >= ANTAGONIZE_STREAK: reason = "boxer guard"
                    else: reason = "bear stance"
                elif wave:
                    gesture, reason = "greet", "hello wave"
                elif peace_streak >= PEACE_STREAK:
                    gesture, reason = "greet", "peace sign"
                elif thumbs_streak >= PEACE_STREAK:
                    gesture, reason = "greet", "thumbs up"

                # edge-triggered: a held gesture fires once, not every frame
                if gesture is not None and gesture != last_gesture:
                    self._emit(gesture, reason)
                last_gesture = gesture

                if gesture:
                    color = (0, 255, 0) if gesture == "greet" else (0, 0, 255)
                    cv2.putText(frame, f"{gesture} ({reason})", (10, 105),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                self._draw_status(frame)
                cv2.imshow(self.window, frame)
                self._show_map()
                self._handle_key(cv2.waitKey(1) & 0xFF)
        finally:
            pose_lm.close()
            hand_lm.close()
            cap.release()


# ----------------------------------------------------------------------------
# Camera selection
# ----------------------------------------------------------------------------
def open_camera(source):
    """source: a camera number (0, 1, 2 ... or "1"), or a stream URL such as
    DroidCam's http://<phone-ip>:4747/video. Raises if it can't be opened."""
    if isinstance(source, str) and source.strip().isdigit():
        source = int(source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Couldn't open camera {source!r}. "
                           "Run with --list-cameras to see which numbers work.")
    return cap


def list_cameras(max_index=6):
    """Open every camera number that works and show a labeled snapshot of
    each in one window, so you can see which number is which camera."""
    tiles = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i)
        ok, frame = cap.read() if cap.isOpened() else (False, None)
        cap.release()
        if not ok:
            continue
        print(f"camera {i}: works ({frame.shape[1]}x{frame.shape[0]})")
        tile = cv2.resize(frame, (320, 240))
        cv2.rectangle(tile, (0, 0), (320, 40), (0, 0, 0), -1)
        cv2.putText(tile, f"--camera {i}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        tiles.append(tile)
    if not tiles:
        print("No cameras found.")
        return
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[r:r + 3]) for r in range(0, len(tiles), 3)]
    cv2.imshow("Cameras (press any key to close)", np.vstack(rows))
    cv2.waitKey(0)
    cv2.destroyAllWindows()
