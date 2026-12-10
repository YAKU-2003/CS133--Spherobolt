"""Arthur — a Sphero BOLT (SB-D2F0) with Arthur Morgan's temperament, run by a
state machine.

Arthur meets a stranger. He idles and looks around until someone greets or
antagonizes him (camera gestures), warms up or gets defensive, gets startled
when bumped or shaken (robot sensors), and after the third social interaction
leaves the scene — calmly if the last one was friendly, angrily if not —
stopping once his wheel encoders say he's gone far enough.

States (one behavior function each):
  IDLE         neutral face, looks left/right (gaze)
  FRIENDLY     smile, voice line, happy spin, approaches the person
  DEFENSIVE    grumpy, voice line, backs away while still facing the person
  STARTLED     shocked face, escalating "hurt" line, flinches back
  LEAVE_CALM   farewell line, turns his back and ambles off
  LEAVE_ANGRY  farewell line, angry shake, then bolts off
  DONE         (terminal) stops and fades out

Sensors used for transitions (see lookup_next_state):
  gesture            camera: greet / antagonize            (user input)
  person_absent_sec  camera: time since a body was in view (user input)
  bumped             BOLT collision detection              (accelerometer)
  shaken             BOLT accelerometer magnitude          (accelerometer)
  traveled_cm        BOLT locator, from the wheel encoders (motor rotation)
  time_in_state      clock

Run:
  python arthur_state_machine.py                 # real robot + camera
  python arthur_state_machine.py --sim           # no robot (simulated), real camera
  python arthur_state_machine.py --sim --no-camera   # keyboard only, for testing transitions
  add --astar to any of these to leave via an A* route (map in arthur_planner.py)
"""
import argparse
import ctypes
import itertools
import math
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

import arthur_fast as af          # must come before any other spherov2 import
from spherov2.types import Color
from arthur_perception import Perception, list_cameras
import arthur_planner as planner

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # project root (this file lives in src/)
POSE_MODEL_PATH = os.path.join(BASE_DIR, "pose_landmarker_lite.task")
HAND_MODEL_PATH = os.path.join(BASE_DIR, "hand_landmarker.task")
AUDIO_DIR = os.path.join(BASE_DIR, "audio")

# ----------------------------------------------------------------------------
# States
# ----------------------------------------------------------------------------
IDLE = "IDLE"
FRIENDLY = "FRIENDLY"
DEFENSIVE = "DEFENSIVE"
STARTLED = "STARTLED"
LEAVE_CALM = "LEAVE_CALM"
LEAVE_ANGRY = "LEAVE_ANGRY"
DONE = "DONE"
TERMINAL_STATE = DONE

# ----------------------------------------------------------------------------
# Tuning — adjust these on the real robot
# ----------------------------------------------------------------------------
INTERACTIONS_BEFORE_LEAVING = 3   # the 3rd greet/antagonize makes Arthur leave
HURT_LIMIT = 3                    # the 3rd bump/shake makes him leave angry
PERSON_GONE_SEC = 10.0            # FRIENDLY/DEFENSIVE -> IDLE when nobody is in view this long
STARTLED_SETTLE_SEC = 3.0         # STARTLED -> IDLE (or back to leaving) after this long
IDLE_LOOK_SEC = 2.5               # how often Arthur glances around while idle
IDLE_LOOK_DEG = 30                # how far he turns to glance

# Proxemics: distances from Arthur's calibrated start spot (the A square), toward you = +.
# Arthur moves TO these distances, so repeated gestures don't make him creep.
FRIENDLY_DISTANCE_CM = 20          # FRIENDLY: comes one square closer
DEFENSIVE_DISTANCE_CM = -40        # DEFENSIVE: backs off two squares, still facing you
APPROACH_SPEED = 50
BACKOFF_SPEED = 90

LEAVE_HEADING = 180                # 0 = toward the person (calibrate with 'x'); 180 = away
LEAVE_CALM_SPEED = 45
LEAVE_CALM_CM = 120                # done after this much wheel travel...
LEAVE_CALM_MAX_SEC = 10.0          # ...or this long, whichever comes first
LEAVE_ANGRY_SPEED = 200
LEAVE_ANGRY_CM = 250
LEAVE_ANGRY_MAX_SEC = 4.0

# A* exit (--astar): Arthur plans a route to the exit square in arthur_planner.MAP
# and follows it with the locator, instead of rolling straight for a distance.
ASTAR_CALM_SPEED = 45
ASTAR_ANGRY_SPEED = 90            # slower than a straight-line bolt so he can still turn at waypoints
ASTAR_MAX_SEC = 40.0              # give up and stop if he hasn't reached the exit by then
HEADING_STEP_DEG = 5              # steer in 5-degree steps so we don't flood BLE with tiny corrections

SHAKE_THRESHOLD_G = 0.6           # |accel| this far from 1 g while stationary = shaken / picked up
SELF_MOTION_GRACE_SEC = 0.5        # ignore bumps/shakes this long after Arthur's own flourishes
TICK_SEC = 0.05                    # state-machine loop period

# ----------------------------------------------------------------------------
# Voice — Arthur Morgan lines via Windows MCI (async, no extra packages)
# ----------------------------------------------------------------------------
GREET_LINES = ["hello-there.mp3", "nice-day-huh.mp3"]
ANTAGONIZE_LINES = ["who-let-this-idiot-run-free.mp3", "-most-folk-wouldn-t-guess-you-were-a-moron.mp3"]
GREET_FAREWELL = "okay-guess-i-ll-see-you-later-then.mp3"
ANTAGONIZE_FAREWELL = "alright-i-m-going.mp3"
HURT_LINES = [                                              # escalating: calm, apologetic, fed up
    "i-feel-fine.mp3",
    "ah-i-m-sorry-i-m-a-bit-distracted.mp3",
    "stop-rijding-like-an-idiot-get-a-hold-of-yourself.mp3",
]
POST_CLIP_PAUSE_SEC = 1.0          # gestures are ignored while Arthur talks, plus this

_mci = ctypes.windll.winmm
_alias_pool = itertools.cycle(range(4))


def say(clip):
    """Play an audio clip asynchronously; returns its length in seconds."""
    path = os.path.join(AUDIO_DIR, clip)
    if not os.path.exists(path):
        print(f"   (missing audio: {clip})")
        return 0.0
    alias = f"voice{next(_alias_pool)}"
    _mci.mciSendStringW(f'close {alias}', None, 0, None)
    _mci.mciSendStringW(f'open "{path}" type mpegvideo alias {alias}', None, 0, None)
    buf = ctypes.create_unicode_buffer(64)
    _mci.mciSendStringW(f'status {alias} length', buf, 64, None)
    try:
        length = int(buf.value) / 1000
    except ValueError:
        length = 3.0
    _mci.mciSendStringW(f'play {alias}', None, 0, None)
    return length


# ----------------------------------------------------------------------------
# Faces (8x8 LED matrix). Off for now: the whole matrix glows one solid
# color instead, so the overhead camera can track Arthur by color.
USE_FACES = False

# ----------------------------------------------------------------------------
ORANGE = Color(255, 40, 0)
GREEN = Color(0, 200, 0)
RED = Color(255, 0, 0)
YELLOW = Color(255, 180, 0)
TRACKING_COLOR = RED       # solid glow used while USE_FACES is False

FACES = {
    "neutral":    (["........", ".XX..XX.", ".XX..XX.", "........",
                    "........", "..XXXX..", "........", "........"], ORANGE),
    "look_left":  (["........", "XX..XX..", "XX..XX..", "........",
                    "........", "..XXXX..", "........", "........"], ORANGE),
    "look_right": (["........", "..XX..XX", "..XX..XX", "........",
                    "........", "..XXXX..", "........", "........"], ORANGE),
    "smile":      (["........", ".XX..XX.", ".XX..XX.", "........",
                    "X......X", "X......X", ".XXXXXX.", "..XXXX.."], GREEN),
    "grumpy":     (["XX....XX", ".XX..XX.", "..X..X..", "........",
                    "..XXXX..", ".XXXXXX.", "X......X", "........"], RED),
    "shocked":    (["XX....XX", "XX....XX", "........", "...XX...",
                    "..X..X..", "..X..X..", "...XX...", "........"], YELLOW),
}


# ----------------------------------------------------------------------------
# Robot — everything Arthur can physically do, on the real BOLT or simulated
# ----------------------------------------------------------------------------
class Robot:
    def __init__(self, b=None, toy=None):
        self.b, self.toy = b, toy
        self.sim = toy is None
        self.heading = 0
        self.speed = 0
        self.grace_until = 0.0          # sensors ignore bumps/shakes until then
        self.faces = None
        self._sim_xy = [0.0, 0.0]
        self._sim_t = time.time()
        self._sim_face = None
        self._last_drive = 0.0

    def load_faces(self):
        if self.sim or not USE_FACES:
            return
        print("Uploading faces to Arthur...")
        self.faces = af.Faces(self.b)
        for name, (glyph, color) in FACES.items():
            self.faces.add(name, glyph, color)
        self.faces.add_flash("angry_flash", FACES["grumpy"][0], RED)
        self.faces.add_fade("fade", FACES["neutral"][0], ORANGE)

    def glow(self, color):
        """Light the whole matrix plus the front and back LEDs one solid color."""
        if self.sim:
            print(f"   glow: {color}")
            return
        self.b.set_main_led(color)
        self.b.set_front_led(color)
        self.b.set_back_led(color)

    def face(self, name):
        if not USE_FACES:
            return
        if self.sim:
            if name != self._sim_face:
                print(f"   face: {name}")
            self._sim_face = name
            return
        self.faces.show(name)

    # --- motion ---
    def _sim_advance(self):
        now = time.time()
        if self.sim and self.speed:
            cm_per_sec = abs(self.speed) / 255 * 200 * (1 if self.speed > 0 else -1)
            d = cm_per_sec * (now - self._sim_t)
            self._sim_xy[0] += d * math.sin(math.radians(self.heading))
            self._sim_xy[1] += d * math.cos(math.radians(self.heading))
        self._sim_t = now

    def drive(self, heading, speed):
        """Keep rolling. Cheap to call every tick: only sends a packet when the
        command changes, plus a keepalive."""
        heading %= 360
        if (heading, speed) == (self.heading, self.speed) and time.time() - self._last_drive < 0.5:
            return
        self._sim_advance()
        self.heading, self.speed = heading, speed
        self._last_drive = time.time()
        if not self.sim:
            af.drive(self.toy, heading, speed)

    def stop(self):
        if self.speed == 0 and time.time() - self._last_drive < 0.5:
            return
        self._sim_advance()
        self.speed = 0
        self._last_drive = time.time()
        if not self.sim:
            af.stop(self.toy, self.heading)

    def turn(self, heading):
        """Rotate in place to face `heading`."""
        self.drive(heading, 0)

    def _flourish(self, seconds):
        self.grace_until = time.time() + seconds + SELF_MOTION_GRACE_SEC

    def move_to_distance(self, target_cm, speed, timeout=2.0, tolerance_cm=4):
        """Roll straight toward/away from the person (heading 0, never turning
        around) until the locator says he's target_cm from his start spot."""
        self.turn(0)
        end = time.time() + timeout
        self._flourish(timeout)
        while time.time() < end:
            xy = self.location()
            if xy is None:
                break
            dy = target_cm - xy[1]
            if abs(dy) <= tolerance_cm:
                break
            self.drive(0, speed if dy > 0 else -speed)
            time.sleep(0.03)
        self.stop()
        self.grace_until = time.time() + SELF_MOTION_GRACE_SEC

    def roll(self, heading, speed, seconds):
        """Short blocking move (negative speed = back away while facing heading)."""
        self._flourish(seconds)
        self.drive(heading, speed)
        time.sleep(seconds)
        self.stop()

    def spin(self, seconds=0.8, steps=8):
        self._flourish(seconds)
        start = self.heading
        for i in range(1, steps + 1):
            self.drive(start + 360 * i // steps, 0)
            time.sleep(seconds / steps)

    def jitter(self, shakes=8, speed=140, step=0.07):
        """Aggressive forward/back shake, staying faced toward the person."""
        self._flourish(shakes * step)
        for i in range(shakes):
            self.drive(self.heading, speed if i % 2 == 0 else -speed)
            time.sleep(step)
        self.stop()

    def recalibrate(self):
        """Current facing becomes heading 0 and current spot becomes (0, 0)."""
        self.stop()
        self.heading = 0
        if self.sim:
            self._sim_xy = [0.0, 0.0]
            return
        try:
            self.b.reset_aim()
            self.toy.reset_locator_x_and_y()
        except Exception as e:
            print("recalibrate failed:", e)

    # --- sensors ---
    def location(self):
        """(x, y) in cm from the BOLT's locator (wheel encoders)."""
        if self.sim:
            self._sim_advance()
            return tuple(self._sim_xy)
        loc = self.b.get_location()
        return (loc["x"], loc["y"]) if loc else None

    def accel_g(self):
        if self.sim:
            return None
        a = self.b.get_acceleration()
        return math.sqrt(a["x"] ** 2 + a["y"] ** 2 + a["z"] ** 2) if a else None


# ----------------------------------------------------------------------------
# Memory + sensor snapshot
# ----------------------------------------------------------------------------
@dataclass
class Memory:
    """What Arthur remembers across states."""
    greet_count: int = 0
    antagonize_count: int = 0
    interactions: int = 0
    hurt_count: int = 0
    leaving: Optional[str] = None        # LEAVE_CALM / LEAVE_ANGRY once he's decided to go
    farewell_said: bool = False
    entered_at: float = field(default_factory=time.time)
    traveled_cm: float = 0.0
    last_xy: Optional[tuple] = None
    trigger: str = ""                    # what caused the latest transition
    gesture: Optional[str] = None        # gesture that caused it, if any
    next_look: float = 0.0
    look_step: int = 0
    grid: Optional[object] = None        # planner.GridMap when --astar is on
    follower: Optional[object] = None    # planner.PathFollower while leaving
    next_map_draw: float = 0.0


@dataclass
class Sensors:
    gesture: Optional[str]          # "greet" / "antagonize" / None — new this tick
    gesture_reason: Optional[str]
    person_absent_sec: float
    bumped: bool
    shaken: bool
    traveled_cm: float              # wheel travel since entering the current state
    time_in_state: float
    at_exit: bool                   # A*: locator says Arthur reached the exit square


_bump_times = []
af.on_collision(lambda: _bump_times.append(time.time()))


def draw_map(robot, eyes, mem, xy):
    if mem.grid is None or time.time() < mem.next_map_draw:
        return
    mem.next_map_draw = time.time() + 0.15
    mode = "angry" if mem.leaving == LEAVE_ANGRY else "calm"
    eyes.set_map(planner.render(mem.grid, mem.follower, xy, robot.heading, mode))


def read_sensors(robot, eyes, mem):
    now = time.time()

    g = eyes.pop_gesture()
    gesture, reason = g if g else (None, None)

    events = eyes.pop_events()
    real_bumps = [t for t in _bump_times if t >= robot.grace_until]
    _bump_times.clear()
    bumped = bool(real_bumps) or "bump" in events

    shaken = "shake" in events
    if robot.speed == 0 and now >= robot.grace_until:
        a = robot.accel_g()
        if a is not None and abs(a - 1.0) > SHAKE_THRESHOLD_G:
            shaken = True

    xy = robot.location()
    if xy is not None:
        if mem.last_xy is not None:
            mem.traveled_cm += math.dist(xy, mem.last_xy)
        mem.last_xy = xy

    # --sim only: hidden obstacles from the map produce a simulated bump
    if (robot.sim and mem.follower and robot.speed > 0 and xy is not None
            and mem.follower.sim_hits_hidden(xy, robot.heading)):
        bumped = True

    draw_map(robot, eyes, mem, xy)
    at_exit = bool(mem.follower and mem.follower.arrived)
    return Sensors(gesture, reason, eyes.seconds_since_person(), bumped, shaken,
                   mem.traveled_cm, now - mem.entered_at, at_exit)


# ----------------------------------------------------------------------------
# Behaviors — one short function per state. `entered` is True on the first
# tick after a transition into the state (including a self-transition).
# ----------------------------------------------------------------------------
def idle(robot, eyes, mem, entered):
    if entered:
        robot.stop()
        robot.face("neutral")
        robot.turn(0)
        mem.next_look = time.time() + IDLE_LOOK_SEC
        mem.look_step = 0
    elif time.time() >= mem.next_look:
        # gaze: glance left, back, right, back
        look = [("look_left", -IDLE_LOOK_DEG), ("neutral", 0),
                ("look_right", IDLE_LOOK_DEG), ("neutral", 0)][mem.look_step % 4]
        robot.face(look[0])
        robot.turn(look[1])
        mem.look_step += 1
        mem.next_look = time.time() + IDLE_LOOK_SEC


def friendly(robot, eyes, mem, entered):
    if not entered:
        return
    mem.greet_count += 1
    mem.interactions += 1
    robot.face("smile")
    clip = GREET_LINES[(mem.greet_count - 1) % len(GREET_LINES)]
    eyes.mute(say(clip) + POST_CLIP_PAUSE_SEC)
    robot.spin(0.8)
    robot.turn(0)
    robot.move_to_distance(FRIENDLY_DISTANCE_CM, APPROACH_SPEED)    # proxemics: comes closer


def defensive(robot, eyes, mem, entered):
    if not entered:
        return
    mem.antagonize_count += 1
    mem.interactions += 1
    robot.face("grumpy")
    clip = ANTAGONIZE_LINES[(mem.antagonize_count - 1) % len(ANTAGONIZE_LINES)]
    eyes.mute(say(clip) + POST_CLIP_PAUSE_SEC)
    robot.turn(0)
    robot.move_to_distance(DEFENSIVE_DISTANCE_CM, BACKOFF_SPEED)    # proxemics: backs off, keeps eye contact


def startled(robot, eyes, mem, entered):
    if not entered:
        return
    if mem.follower and mem.trigger == "hit something" and mem.last_xy is not None:
        mem.follower.on_bump(mem.last_xy, robot.heading)  # remember the obstacle for the replan
    mem.hurt_count += 1
    robot.face("shocked")
    clip = HURT_LINES[min(mem.hurt_count, len(HURT_LINES)) - 1]
    eyes.mute(say(clip) + POST_CLIP_PAUSE_SEC)
    robot.jitter(shakes=4, speed=100)
    robot.roll(robot.heading, -80, 0.4)                 # flinch back


def _start_leaving(robot, eyes, mem, face, farewell):
    if not mem.farewell_said:
        mem.farewell_said = True
        robot.face(face)
        eyes.mute(say(farewell) + 999)                  # he's done listening
        time.sleep(1.0)


def _plan_exit(robot, mem, mode):
    """--astar: (re)plan a route from where Arthur is now to the exit."""
    if mem.grid is None:
        return
    if mem.follower is None or mem.follower.mode != mode:
        mem.follower = planner.PathFollower(mem.grid, mode)
    xy = robot.location() or (0.0, 0.0)
    if not mem.follower.plan(xy):
        mem.follower = None                              # no route: fall back to rolling straight away


def _follow_exit(robot, mem, speed, fallback_speed):
    if mem.follower is None:
        robot.drive(LEAVE_HEADING, fallback_speed)
        return
    heading = mem.follower.heading_from(robot.location() or (0.0, 0.0))
    if heading is None:
        robot.stop()                                     # at the exit
    else:
        robot.drive(round(heading / HEADING_STEP_DEG) * HEADING_STEP_DEG, speed)


def leave_calm(robot, eyes, mem, entered):
    if entered:
        mem.leaving = LEAVE_CALM
        _start_leaving(robot, eyes, mem, "smile", GREET_FAREWELL)
        robot.face("smile")
        _plan_exit(robot, mem, "calm")                   # polite route: keeps out of your space
    _follow_exit(robot, mem, ASTAR_CALM_SPEED, LEAVE_CALM_SPEED)


def leave_angry(robot, eyes, mem, entered):
    if entered:
        first = not mem.farewell_said
        mem.leaving = LEAVE_ANGRY
        _start_leaving(robot, eyes, mem, "angry_flash" if not robot.sim else "grumpy", ANTAGONIZE_FAREWELL)
        if first:
            robot.face("angry_flash" if not robot.sim else "grumpy")
            robot.jitter(shakes=10)
        robot.face("grumpy")
        _plan_exit(robot, mem, "angry")                  # shortest route, right past you
    _follow_exit(robot, mem, ASTAR_ANGRY_SPEED, LEAVE_ANGRY_SPEED)


def done(robot, eyes, mem, entered):
    robot.stop()
    robot.face("fade" if not robot.sim else "off")
    time.sleep(1.0)


BEHAVIORS = {
    IDLE: idle,
    FRIENDLY: friendly,
    DEFENSIVE: defensive,
    STARTLED: startled,
    LEAVE_CALM: leave_calm,
    LEAVE_ANGRY: leave_angry,
    DONE: done,
}


def run_behavior(state, robot, eyes, mem, entered):
    BEHAVIORS[state](robot, eyes, mem, entered)


# ----------------------------------------------------------------------------
# Transitions — (current state, sensors) -> (next state, trigger label).
# A trigger of None means "nothing happened, stay put"; any other label is a
# transition (possibly back into the same state, which re-runs its entry).
# ----------------------------------------------------------------------------
def _social(s, mem):
    """Where a greet/antagonize gesture leads from any social state."""
    last = mem.interactions + 1 >= INTERACTIONS_BEFORE_LEAVING
    if s.gesture == "greet":
        return (LEAVE_CALM if last else FRIENDLY), f"greet ({s.gesture_reason})"
    return (LEAVE_ANGRY if last else DEFENSIVE), f"antagonize ({s.gesture_reason})"


def lookup_next_state(state, s, mem):
    if state == IDLE:
        if s.bumped:  return STARTLED, "bumped"
        if s.shaken:  return STARTLED, "shaken"
        if s.gesture: return _social(s, mem)
        return IDLE, None

    if state in (FRIENDLY, DEFENSIVE):
        if s.bumped:  return STARTLED, "bumped"
        if s.shaken:  return STARTLED, "shaken"
        if s.gesture: return _social(s, mem)
        if s.person_absent_sec > PERSON_GONE_SEC:
            return IDLE, f"no person for {PERSON_GONE_SEC:.0f}s"
        return state, None

    if state == STARTLED:
        if s.bumped:  return STARTLED, "bumped again"
        if s.shaken:  return STARTLED, "shaken again"
        if s.gesture and not mem.leaving:
            return _social(s, mem)
        if s.time_in_state > STARTLED_SETTLE_SEC:
            if mem.hurt_count >= HURT_LIMIT:
                return LEAVE_ANGRY, f"hurt {mem.hurt_count}x, fed up"
            if mem.leaving:
                return mem.leaving, "settled, keeps leaving"
            return IDLE, f"calm for {STARTLED_SETTLE_SEC:.0f}s"
        return STARTLED, None

    if state in (LEAVE_CALM, LEAVE_ANGRY):
        if s.bumped:
            return STARTLED, "hit something"
        if mem.follower is not None:                     # --astar: done when the plan says so
            if s.at_exit:
                return DONE, "reached the exit square"
            if s.time_in_state >= ASTAR_MAX_SEC:
                return DONE, f"no exit after {ASTAR_MAX_SEC:.0f}s"
            return state, None
        target_cm, max_sec = ((LEAVE_CALM_CM, LEAVE_CALM_MAX_SEC) if state == LEAVE_CALM
                              else (LEAVE_ANGRY_CM, LEAVE_ANGRY_MAX_SEC))
        if s.traveled_cm >= target_cm:
            return DONE, f"traveled {s.traveled_cm:.0f} cm"
        if s.time_in_state >= max_sec:
            return DONE, f"rolled {max_sec:.0f}s"
        return state, None

    return DONE, None


# ----------------------------------------------------------------------------
# Main loop
# ----------------------------------------------------------------------------
def run(robot, eyes, use_astar=False):
    mem = Memory()
    if use_astar:
        mem.grid = planner.GridMap()
    state, entered = IDLE, True
    print(f"[start] -> {state}")
    eyes.set_status(state, "waiting for someone")
    while state != TERMINAL_STATE:
        if eyes.stopped.is_set():
            print("[quit]")
            break
        key = eyes.pop_key()
        if key == 27:
            print("[quit]")
            break
        if key == ord("x"):
            robot.recalibrate()
            mem.last_xy = None
            print("-- recalibrated: Arthur's current facing = 'toward the person', "
                  "and his current spot = the A square on the map --")

        run_behavior(state, robot, eyes, mem, entered)
        s = read_sensors(robot, eyes, mem)
        nxt, trigger = lookup_next_state(state, s, mem)

        entered = trigger is not None
        if entered:
            print(f"[{time.strftime('%H:%M:%S')}] {state} --{trigger}--> {nxt}")
            eyes.set_status(nxt, f"{state} --{trigger}--> {nxt}")
            if nxt != state:
                robot.stop()
            mem.entered_at = time.time()
            mem.traveled_cm = 0.0
            mem.trigger, mem.gesture = trigger, s.gesture
            state = nxt
        time.sleep(TICK_SEC)

    if state == TERMINAL_STATE:
        run_behavior(DONE, robot, eyes, mem, True)
        eyes.set_status(DONE, "Arthur has left. Esc to close.")
        print("[done] Arthur has left the scene.")
        while not eyes.stopped.is_set() and eyes.pop_key() != 27:
            time.sleep(0.1)
    robot.stop()


def _find_bolt_on_clean_thread():
    """The BLE scan must run on a thread that never touched COM — importing
    mediapipe already set the main thread's COM state to STA, and bleak's
    WinRT backend needs MTA."""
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


def main():
    ap = argparse.ArgumentParser(description="Arthur state machine")
    ap.add_argument("--sim", action="store_true", help="no robot: simulate motion and sensors")
    ap.add_argument("--no-camera", action="store_true", help="keyboard test inputs only")
    ap.add_argument("--camera", default="0",
                    help="camera number (see --list-cameras), or a stream URL like "
                         "DroidCam's http://<phone-ip>:4747/video")
    ap.add_argument("--list-cameras", action="store_true",
                    help="show a snapshot from every camera with its number, then exit")
    ap.add_argument("--astar", action="store_true", help="leave via an A* route to the exit in arthur_planner.MAP")
    args = ap.parse_args()

    if args.list_cameras:
        list_cameras()
        return

    eyes = Perception(POSE_MODEL_PATH, HAND_MODEL_PATH, use_camera=not args.no_camera,
                      camera_index=args.camera)

    if args.sim:
        eyes.start()
        try:
            run(Robot(), eyes, use_astar=args.astar)
        finally:
            eyes.stop()
        return

    from spherov2.sphero_edu import SpheroEduAPI
    print(f"Connecting to {af.BOLT_NAME} — shake it awake...")
    toy = _find_bolt_on_clean_thread()
    print(f"Connected to {toy.name}")
    with SpheroEduAPI(toy) as b:
        af.speed_up(toy, collisions=True, sensors=("locator", "accelerometer"))
        robot = Robot(b, toy)
        robot.load_faces()
        if not USE_FACES:
            robot.glow(TRACKING_COLOR)
        print("Put Arthur on the A square, point him toward where you'll stand, and press 'x' in the window.")
        eyes.start()
        try:
            run(robot, eyes, use_astar=args.astar)
        finally:
            eyes.stop()
            robot.stop()


if __name__ == "__main__":
    main()
