"""Latency fixes for Arthur (Sphero BOLT SB-D2F0) on top of spherov2.

Import this module BEFORE anything else imports spherov2 — it installs the
Python 3.13+ partialmethod shim that spherov2 needs.

Where the delay came from (read from spherov2's source):
  * every command is a BLE write-with-response, then a fixed 75 ms sleep
    (BOLT.toy_type.cmd_safe_interval), then a wait for the robot's reply —
    roughly 100-150 ms per command, strictly one at a time;
  * set_heading() + set_speed() each send their own drive packet;
  * drawing a face pixel-by-pixel was ~25-30 commands (~3 s);
  * SpheroEduAPI streams 9 sensors every 250 ms that nothing here reads.

What this module does about it:
  * drive()           one drive packet for heading+speed (optionally fire-and-forget)
  * quiet_sensors()   stops the unused sensor stream
  * set_cmd_interval  shortens the 75 ms inter-packet sleep (opt-in)
  * Faces             uploads each face to the BOLT once at startup as a matrix
                      animation, so switching faces is ONE command
"""
import functools
import math
import time
import ctypes

# --- Python 3.13+ compat shim: spherov2's Toy.implements() checks for
# functools.partialmethod's old `_partialmethod` marker. Must run before
# spherov2 is imported. ---
_orig_make_unbound_method = functools.partialmethod._make_unbound_method
def _make_unbound_method_compat(self):
    method = _orig_make_unbound_method(self)
    method._partialmethod = self
    return method
if not getattr(functools.partialmethod, "_arthur_patched", False):
    functools.partialmethod._make_unbound_method = _make_unbound_method_compat
    functools.partialmethod._arthur_patched = True

# --- Collision-notify safety patch (from pluto_final.py): MUST run before
# spherov2.toy.bolt is imported, because BOLT captures this handler by value
# at class-definition time. spherov2's collision packet parser doesn't match
# the BOLT's real packet size and crashes, so we skip parsing entirely — a
# packet arriving is enough to call it a hit. Register callbacks with
# on_collision(fn). ---
from spherov2.commands.sensor import Sensor as _SensorForPatch
_collision_callbacks = []

def on_collision(fn):
    """Call fn() (no args) every time the BOLT reports a collision."""
    _collision_callbacks.append(fn)

def _safe_collision_helper(listener, packet):
    for fn in list(_collision_callbacks):
        try:
            fn()
        except Exception as e:
            print("collision callback error:", e)

_SensorForPatch.collision_detected_notify = (
    _SensorForPatch.collision_detected_notify[0], _safe_collision_helper)

from spherov2 import scanner
from spherov2.toy.bolt import BOLT
from spherov2.commands.drive import Drive, DriveFlags
from spherov2.controls.v2 import Packet, Processors
from spherov2.helper import to_bytes
from spherov2.types import Color

# ----------------------------------------------------------------------------
# Settings — the two risky ones are off by default. Turn them on one at a time
# and watch for dropped/ignored commands.
# ----------------------------------------------------------------------------
BOLT_NAME = "SB-D2F0"            # only ever connect to this robot
SCAN_TIMEOUT_SEC = 6.0

CMD_INTERVAL_SEC = 0.075         # library default. Try 0.03 for snappier response;
                                 # if commands start getting ignored, raise it again.
FIRE_AND_FORGET_DRIVE = False    # True = drive packets don't wait for the robot's
                                 # reply. Fastest driving; a lost packet is covered
                                 # by the next update / keepalive.
USE_MATRIX_ANIMATIONS = True     # False = fall back to line-based face drawing
                                 # (~10 commands/face instead of 1) if faces
                                 # don't show up on your firmware.

BLACK = Color(0, 0, 0)


# ----------------------------------------------------------------------------
# Connection
# ----------------------------------------------------------------------------
def _norm(name):
    return (name or "").replace("-", "").replace(" ", "").upper()


def find_named_bolt(name=BOLT_NAME, attempts=3):
    """Return only the BOLT whose name matches (case/dash-insensitive). Never
    falls back to a different robot."""
    for i in range(attempts):
        toys = scanner.find_toys(timeout=SCAN_TIMEOUT_SEC)
        print(f"scan {i + 1}/{attempts}: found {[t.name for t in toys] or 'nothing'}")
        for t in toys:
            if _norm(t.name) == _norm(name):
                return t
    raise RuntimeError(f"{name} not found — shake it awake and make sure it's charged")


def set_cmd_interval(sec):
    """spherov2 sleeps this long after EVERY packet. Read on each send, so it
    can be changed at any time."""
    BOLT.toy_type = BOLT.toy_type._replace(cmd_safe_interval=sec)


def quiet_sensors(toy):
    """SpheroEduAPI turns on 9-sensor streaming at connect; nothing here reads
    it, and every incoming packet spawns a Python thread. Turn it off."""
    try:
        toy.sensor_control.disable_all()
    except Exception as e:
        print(f"(couldn't disable sensor streaming: {e})")


def disable_collisions(toy):
    try:
        from spherov2.commands.sensor import CollisionDetectionMethods
        toy.configure_collision_detection(CollisionDetectionMethods.NO_COLLISION_DETECTION, 0, 0, 0, 0, 0)
    except Exception:
        pass


def enable_collisions(toy):
    """Accelerometer-based collision detection, same thresholds as
    pluto_final.py. Hits are delivered to on_collision() callbacks."""
    try:
        from spherov2.commands.sensor import CollisionDetectionMethods
        toy.configure_collision_detection(
            CollisionDetectionMethods.ACCELEROMETER_BASED_DETECTION, 90, 90, 130, 130, 100)
        return True
    except Exception as e:
        print("collision setup failed (continuing without it):", e)
        return False


def stream_sensors(toy, sensors, interval_ms=150):
    """Replace SpheroEduAPI's 9-sensor stream with just `sensors` (e.g.
    "locator", "accelerometer"), read back via b.get_location() etc."""
    try:
        sc = toy.sensor_control
        sc.disable_all()
        sc.set_interval(interval_ms)
        sc.enable(*sensors)
    except Exception as e:
        print(f"(couldn't configure sensor streaming: {e})")


def speed_up(toy, collisions=False, sensors=()):
    """Apply all the safe fixes. Call once, right after connecting. Pass
    collisions=True / sensors=(...) to keep the ones you actually read."""
    set_cmd_interval(CMD_INTERVAL_SEC)
    if collisions:
        enable_collisions(toy)
    else:
        disable_collisions(toy)
    if sensors:
        stream_sensors(toy, sensors)
    else:
        quiet_sensors(toy)


# ----------------------------------------------------------------------------
# Driving
# ----------------------------------------------------------------------------
def drive(toy, heading, speed, wait=None):
    """Heading + speed in ONE drive packet (set_heading + set_speed sends two).
    `toy` is the raw BOLT, not the SpheroEduAPI wrapper. wait=False skips
    waiting for the robot's reply (see FIRE_AND_FORGET_DRIVE).
    Negative speed = reverse: keep facing `heading` and back away from it."""
    if wait is None:
        wait = not FIRE_AND_FORGET_DRIVE
    flags = DriveFlags.FORWARD
    if speed < 0:
        flags = DriveFlags.BACKWARD
    speed = min(255, abs(int(speed)))
    heading = int(heading) % 360
    if wait:
        toy.drive_with_heading(speed, heading, flags)
        return
    pkt = Drive._encode(toy, 7, Processors.SECONDARY, [speed, *to_bytes(heading, 2), flags])
    pkt = pkt._replace(flags=Packet.Flags(int(pkt.flags) & ~int(Packet.Flags.requests_response)))
    toy._Toy__packet_queue.put(pkt.build())   # spherov2's send queue; nobody waits on a reply


def stop(toy, heading=0):
    drive(toy, heading, 0, wait=True)          # always confirm stops


_user32 = ctypes.windll.user32
_VK = {"w": 0x57, "a": 0x41, "s": 0x53, "d": 0x44, "space": 0x20}


def key_down(name):
    return bool(_user32.GetAsyncKeyState(_VK[name]) & 0x8000)


def window_focused(title):
    buf = ctypes.create_unicode_buffer(64)
    _user32.GetWindowTextW(_user32.GetForegroundWindow(), buf, 64)
    return buf.value == title


def wasd_heading(window_title):
    """Heading (0=forward, 90=right, ...) from the W/A/S/D keys currently held,
    or None. Only reads keys while `window_title` is the focused window."""
    if not window_focused(window_title) or key_down("space"):
        return None
    dx = key_down("d") - key_down("a")
    dy = key_down("w") - key_down("s")
    if not (dx or dy):
        return None
    return int(math.degrees(math.atan2(dx, dy))) % 360


class DriveSender:
    """Sends a drive packet only when heading/speed changes, plus a keepalive
    resend while moving (covers any packet lost in fire-and-forget mode)."""
    KEEPALIVE_SEC = 0.5

    def __init__(self, toy):
        self.toy = toy
        self.last = None
        self.last_sent = 0.0
        self.heading = 0         # stop at the heading we were moving in, so
                                 # the robot doesn't swivel back to 0 on release

    def invalidate(self):
        self.last = None

    def update(self, heading, speed):
        want = (heading, speed) if heading is not None else (None, 0)
        now = time.time()
        moving = want[0] is not None
        if want == self.last and not (moving and now - self.last_sent > self.KEEPALIVE_SEC):
            return want
        try:
            if moving:
                drive(self.toy, want[0], want[1])
                self.heading = want[0]
            else:
                stop(self.toy, self.heading)
        except Exception as e:
            print(f"BLE command failed: {e}")
        self.last, self.last_sent = want, now
        return want


# ----------------------------------------------------------------------------
# Faces
# ----------------------------------------------------------------------------
def _glyph_frame(glyph, index=1):
    return [[index if ch == "X" else 0 for ch in row] for row in glyph]


def _scale(color, f):
    return Color(int(color.r * f), int(color.g * f), int(color.b * f))


class Faces:
    """Uploads each face to the BOLT once as a matrix animation; showing a
    face afterwards is a single command instead of ~25-30 pixel writes.

        faces = Faces(b)                          # b = SpheroEduAPI
        faces.add("smile", BOT_SMILE, GREEN)
        faces.add_fade("fade", BOT_RESTING, ORANGE)
        faces.show("smile")
    """
    def __init__(self, b, use_animations=USE_MATRIX_ANIMATIONS):
        self.b = b
        self.use_animations = use_animations
        self.ids = {}            # name -> animation id on the robot
        self.glyphs = {}         # name -> (glyph, color) for the fallback path
        self.durations = {}      # name -> seconds (non-looping animations)
        self._next_id = 0        # mirrors SpheroEduAPI's own counter (starts at 0)

    def _register(self, name, frames, palette, fps, transition=False):
        if not self.use_animations:
            return
        try:
            self.b.register_matrix_animation(frames, palette, fps, transition)
            self.ids[name] = self._next_id
            self._next_id += 1
        except Exception as e:
            print(f"(matrix animations unavailable, using line drawing: {e})")
            self.use_animations = False

    def add(self, name, glyph, color):
        self.glyphs[name] = (glyph, color)
        self._register(name, [_glyph_frame(glyph)], [BLACK, color], fps=1)

    def add_flash(self, name, glyph, color, fps=10):
        """Face that blinks between `color` and off — loops until replaced."""
        self.glyphs[name] = (glyph, color)
        self._register(name, [_glyph_frame(glyph), _glyph_frame(glyph, 0)], [BLACK, color], fps=fps)

    def add_fade(self, name, glyph, color, steps=6, fps=10):
        """Face that dims from `color` to black once."""
        self.glyphs[name] = (glyph, BLACK)       # fallback just ends dark
        palette = [BLACK] + [_scale(color, (steps - i) / steps) for i in range(steps)]
        frames = [_glyph_frame(glyph, i + 1) for i in range(steps)] + [_glyph_frame(glyph, 0)]
        self.durations[name] = (steps + 1) / fps
        self._register(name, frames, palette, fps=fps)

    def show(self, name, loop=None):
        """Display a face. Looping by default (keeps a static face up);
        fade animations play once."""
        if loop is None:
            loop = name not in self.durations
        if self.use_animations and name in self.ids:
            self.b.play_matrix_animation(self.ids[name], loop)
        else:
            glyph, color = self.glyphs[name]
            draw_glyph_lines(self.b, glyph, color)

    def duration(self, name):
        return self.durations.get(name, 0.0)


def draw_glyph_lines(b, glyph, color):
    """Fallback: one command per horizontal run of lit pixels (~10 for a face)
    instead of one per pixel."""
    b.set_matrix_fill(0, 0, 7, 7, BLACK)
    if color == BLACK:
        return
    for y, row in enumerate(glyph):
        x = 0
        while x < 8:
            if row[x] != "X":
                x += 1
                continue
            end = x
            while end + 1 < 8 and row[end + 1] == "X":
                end += 1
            if end == x:
                b.set_matrix_pixel(x, y, color)
            else:
                b.set_matrix_line(x, y, end, y, color)
            x = end + 1
