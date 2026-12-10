"""State machine assignment: Arthur finds Lenny.

Same window, camera and A* as arthur_finds_lenny.py, but Arthur's behavior
is organized as a state machine:

  IDLE      sits glowing red, waiting                  Go pressed            -> SEARCH
  SEARCH    stopped, waits until the camera sees       Arthur + Lenny seen   -> APPROACH
            both Arthur and Lenny                      Stop pressed          -> IDLE
  APPROACH  drives the A* route around obstacles       next to Lenny         -> GREET
                                                       no route              -> BLOCKED
                                                       bumped (collision)    -> STARTLED
                                                       lost sight of either  -> SEARCH
                                                       Stop pressed          -> IDLE
  BLOCKED   stopped, re-plans until a route opens      route found           -> APPROACH
                                                       bumped                -> STARTLED
                                                       lost sight of either  -> SEARCH
                                                       Stop pressed          -> IDLE
  STARTLED  flinches back from whatever he hit,        bumped again          -> STARTLED
            then settles                               settled, Lenny seen   -> APPROACH
                                                       settled, Lenny gone   -> SEARCH
  GREET     stops and says "hey Lenny"                 line finished         -> DONE
                                                       petted                -> ANNOYED
                                                       Stop pressed          -> IDLE
  ANNOYED   someone pets him: grumbles a line          petted again          -> ANNOYED
            ("you're annoying me", ...) and shakes     settled, mid-run      -> SEARCH
            his head                                   settled, not running  -> IDLE
  DONE      terminal state: the run is over

  IDLE, SEARCH and BLOCKED also go to ANNOYED when petted (he has to be
  standing still for the light sensor to be trusted).

Sensors behind the transitions:
  - overhead camera: where Arthur (red glow), Lenny (yellow) and obstacles are
  - BOLT collision detection (accelerometer): bumps
  - BOLT ambient light sensor: a hand over Arthur changes the light it sees
    sharply compared with the normal level, which counts as being petted
  - time spent in the current state
  - user input: the Go and Stop buttons

The core loop (see run_state_machine) is the one the assignment asks for:
    while state != DONE:
        run_behavior(state)
        state = lookup_next_state(state, read_sensors())
After DONE the machine starts over in IDLE, so Go starts a new run.

Run from src/:   python arthur_lenny_states.py
"""
import math
import time
import tkinter as tk
from dataclasses import dataclass, field

import arthur_fast as af
import arthur_finds_lenny as base
from arthur_finds_lenny import (ArthurFindsLenny, plan_path, say_random_line,
                                screen_angle, wrap180)

IDLE, SEARCH, APPROACH, BLOCKED, STARTLED, GREET, ANNOYED, DONE = (
    "IDLE", "SEARCH", "APPROACH", "BLOCKED", "STARTLED", "GREET", "ANNOYED", "DONE")

TICK_SEC = 0.1
STARTLED_BACKUP_SPEED, STARTLED_BACKUP_SEC = 60, 0.4
STARTLED_SETTLE_SEC = 2.0
GREET_SEC = 3.0                 # long enough for the longest clip
BUMP_GRACE_SEC = 0.6            # ignore "bumps" right after Arthur starts/turns hard himself

# Petting, via the light sensor on top of Arthur
ANNOYED_LINES = ["you-re-annoying-me.mp3", "mind-your-own-business.mp3",
                 "this-is-not-what-i-want-to-deal-with-right-now-okay.mp3"]   # in this order, then repeats
PET_CHANGE = 0.35               # petted = light differs from normal by more than 35% ...
PET_HOLD_SEC = 0.3              # ... for at least this long
STILL_FOR_SEC = 1.0             # only trust the light sensor once he's been stopped this long
BASELINE_FOLLOW = 0.05          # how quickly "normal light" follows slow changes (room lights etc.)
LIGHT_POLL_SEC = 0.3            # if streaming gives nothing, ask the robot directly this often
ANNOYED_SHAKE_DEG, ANNOYED_SHAKES = 35, 2
ANNOYED_MIN_SEC = 3.5           # longest annoyed line is 3.2 s


@dataclass
class Sensors:
    go: bool                    # Go button pressed since last check
    stop: bool                  # Stop button pressed since last check
    arthur: tuple               # (x, y, r) where the camera sees Arthur (lag-corrected), or None
    lenny: tuple                # (x, y, r) or None
    gap_px: float               # distance between their edges, or inf
    path: list                  # A* route Arthur -> Lenny, or None if blocked
    bumped: bool                # collision since last check
    petted: bool                # light sensor says a hand is over him (only while he's still)
    running: bool               # in the middle of a find-Lenny run (Go pressed, not finished/stopped)
    time_in_state: float


@dataclass
class Memory:
    entered_at: float = field(default_factory=time.time)
    entered: bool = True        # first tick in this state?
    sensors: Sensors = None     # latest reading, used by the behaviors
    last_sent: tuple = None     # (heading, speed) last drive command
    sent_at: float = 0.0
    track: list = field(default_factory=list)   # recent (t, x, y) of Arthur
    steady_since: float = 0.0
    planned_at: float = 0.0
    path: list = None
    clip: str = None
    clip_sec: float = 0.0


class ArthurLennyStates(ArthurFindsLenny):
    def __init__(self, root):
        self.state = IDLE
        self.go_flag = self.stop_flag = False
        self.bump_flag = False
        self.ignore_bumps_until = 0.0
        self.idle_note = ""
        self.lights_at = time.time()
        self.running = False
        self.annoyed_count = 0
        self.light = None               # latest light reading
        self.light_normal = None        # baseline light level
        self.light_odd_since = None     # when the light first looked "petted"
        self.light_polled_at = 0.0
        self.stopped_since = time.time()
        self.light_info = ""
        super().__init__(root)
        root.title("Arthur finds Lenny — state machine")
        af.on_collision(self._on_collision)

    @property
    def robot_status(self):
        return self._status + self.light_info

    @robot_status.setter
    def robot_status(self, text):
        self._status = text

    # --- user input ---
    def set_mode(self, mode):
        if mode == "go":
            self.go_flag = True
        else:
            self.stop_flag = True

    def _on_collision(self):
        if time.time() > self.ignore_bumps_until:
            self.bump_flag = True

    # --- low-level motion helpers ---
    def _drive(self, toy, heading, speed, mem):
        hard_turn = mem.last_sent is None or abs(wrap180(heading - mem.last_sent[0])) > 45 or not mem.last_sent[1]
        if hard_turn:
            self.ignore_bumps_until = time.time() + BUMP_GRACE_SEC
        af.drive(toy, heading, speed)
        mem.last_sent, mem.sent_at = (heading, speed), time.time()
        if speed:
            self.stopped_since = None

    def _stop(self, toy, mem):
        if mem.last_sent is None or mem.last_sent[1]:
            af.stop(toy, mem.last_sent[0] if mem.last_sent else 0)
        mem.last_sent = (mem.last_sent[0] if mem.last_sent else 0, 0)
        if self.stopped_since is None:
            self.stopped_since = time.time()

    # --- light sensor (petting) ---
    def read_light(self):
        """Latest ambient light value from Arthur, or None."""
        b = getattr(self, "b", None)
        if b is None:
            return self.light                       # simulation: tests set self.light directly
        try:
            v = b.get_luminosity()                  # streamed value
            if v is None and time.time() - self.light_polled_at > LIGHT_POLL_SEC:
                self.light_polled_at = time.time()
                v = b.get_luminosity_direct()       # not streaming: ask directly
            if isinstance(v, dict):
                v = next(iter(v.values()))
            return float(v) if v is not None else self.light
        except Exception:
            return self.light

    def sense_petting(self):
        """True while the light has looked very different from normal for a
        moment. Only trusted once Arthur has been standing still a while."""
        now = time.time()
        self.light = self.read_light()
        still = self.stopped_since is not None and now - self.stopped_since > STILL_FOR_SEC
        if self.light is None or not still:
            self.light_odd_since = None
            self.light_info = ""
            return False
        if self.light_normal is None:
            self.light_normal = self.light
        change = abs(self.light - self.light_normal) / max(self.light_normal, 1.0)
        if change > PET_CHANGE:
            self.light_odd_since = self.light_odd_since or now
        else:
            self.light_odd_since = None
            self.light_normal += BASELINE_FOLLOW * (self.light - self.light_normal)
        self.light_info = f"      |  light {self.light:.0f} (normal {self.light_normal:.0f})"
        return self.light_odd_since is not None and now - self.light_odd_since >= PET_HOLD_SEC

    # ------------------------------------------------------------------------
    # Sensors
    # ------------------------------------------------------------------------
    def read_sensors(self, mem):
        now = time.time()
        arthur, lenny = self.fresh("arthur"), self.fresh("lenny")
        if arthur:
            mem.track = [p for p in mem.track if now - p[0] < base.CHECK_WINDOW_SEC] + [(now, arthur[0], arthur[1])]
            arthur = self.predict(arthur, mem.track)
        gap = path = None
        if arthur and lenny:
            gap = math.hypot(lenny[0] - arthur[0], lenny[1] - arthur[1]) - lenny[2] - arthur[2]
            if now - mem.planned_at > base.REPLAN_SEC or mem.path is None:
                mask = self.obstacle_mask
                mem.path = (plan_path(mask, arthur[:2], lenny[:2], arthur[2]) if mask is not None
                            else [arthur[:2], lenny[:2]])
                mem.planned_at = now
            path = mem.path
        self.mode = "go" if self.state in (APPROACH, BLOCKED) else "idle"
        self.path = path if self.mode == "go" else None                   # drawn in the window
        if now - self.lights_at > base.LED_REFRESH_SEC:                   # keep every LED red
            self.lights_on()
            self.lights_at = now
        s = Sensors(go=self.go_flag, stop=self.stop_flag,
                    arthur=arthur[:3] if arthur else None, lenny=lenny[:3] if lenny else None,
                    gap_px=gap if gap is not None else float("inf"), path=path,
                    bumped=self.bump_flag, petted=self.sense_petting(), running=self.running,
                    time_in_state=now - mem.entered_at)
        self.go_flag = self.stop_flag = self.bump_flag = False
        return s

    # ------------------------------------------------------------------------
    # Behaviors — one short function per state, run once per tick
    # ------------------------------------------------------------------------
    def idle(self, toy, mem):
        if mem.entered:
            self._stop(toy, mem)
            self.running = False
        self.robot_status = "IDLE — press 'Go find Lenny'." + (f"  ({self.idle_note})" if self.idle_note else "")

    def search(self, toy, mem):
        if mem.entered:
            self._stop(toy, mem)
            self.running = True
        s = mem.sensors
        missing = [n for n, v in (("Arthur", s and s.arthur), ("Lenny", s and s.lenny)) if not v]
        self.robot_status = "SEARCH — looking for " + " and ".join(missing or ["..."])

    def approach(self, toy, mem):
        if self.cal is None:                       # first time: learn the camera <-> heading mapping
            self.ignore_bumps_until = time.time() + 30
            self.cal = self.calibrate(toy)
            self.ignore_bumps_until = time.time() + BUMP_GRACE_SEC
            mem.track, mem.path, mem.last_sent = [], None, None
            if self.cal is None:
                self.idle_note = self.robot_status     # why the test moves failed
                self.stop_flag = True                  # back to IDLE
            return
        self.idle_note = ""
        s = mem.sensors
        if not s or not s.arthur or not s.path:
            return
        now = time.time()
        if mem.last_sent and mem.last_sent[1] and \
                now - mem.steady_since > base.CHECK_AFTER_SEC + self.lag + base.CHECK_WINDOW_SEC:
            self.correct_direction(mem.last_sent[0], mem.track)
        target = s.path[1] if len(s.path) > 1 else s.lenny[:2]
        offset, sign = self.cal
        heading = int(sign * (screen_angle(target[0] - s.arthur[0], target[1] - s.arthur[1]) - offset)) % 360
        speed = int(max(base.DRIVE_SPEED_MIN, min(base.DRIVE_SPEED_MAX, base.DRIVE_SPEED_MIN + 0.4 * s.gap_px)))
        if mem.last_sent is None or abs(wrap180(heading - mem.last_sent[0])) > 20:
            mem.steady_since = now
        if (mem.last_sent is None or abs(wrap180(heading - mem.last_sent[0])) > 5
                or abs(speed - mem.last_sent[1]) > 5 or now - mem.sent_at > 0.5):
            self._drive(toy, heading, speed, mem)
        turns = max(0, len(s.path) - 2)
        self.robot_status = (f"APPROACH — {s.gap_px:.0f} px to Lenny"
                             + (f", {turns} turn(s) around obstacles" if turns else ""))

    def blocked(self, toy, mem):
        if mem.entered:
            self._stop(toy, mem)
        self.robot_status = "BLOCKED — no way through to Lenny. Waiting for a route to open."

    def startled(self, toy, mem):
        if mem.entered:
            heading = mem.last_sent[0] if mem.last_sent else 0
            self.ignore_bumps_until = time.time() + STARTLED_BACKUP_SEC + BUMP_GRACE_SEC
            af.drive(toy, heading, -STARTLED_BACKUP_SPEED)      # flinch back, still facing the hit
            time.sleep(STARTLED_BACKUP_SEC)
            af.stop(toy, heading)
            mem.last_sent = (heading, 0)
            mem.path = None                                      # re-plan after the bump
        self.robot_status = "STARTLED — bumped into something!"

    def greet(self, toy, mem):
        if mem.entered:
            self._stop(toy, mem)
            mem.clip = say_random_line()
        self.robot_status = f"GREET — found Lenny! ({mem.clip})"

    def annoyed(self, toy, mem):
        if mem.entered:
            self._stop(toy, mem)
            line = ANNOYED_LINES[min(self.annoyed_count, len(ANNOYED_LINES) - 1)]
            self.annoyed_count += 1
            mem.clip, mem.clip_sec = line, base.say(line)
            heading = mem.last_sent[0] if mem.last_sent else 0
            for _ in range(ANNOYED_SHAKES):                       # shake his "head": turn in place
                for d in (ANNOYED_SHAKE_DEG, -ANNOYED_SHAKE_DEG):
                    af.drive(toy, heading + d, 0)
                    time.sleep(0.2)
            af.drive(toy, heading, 0)
            self.stopped_since = time.time()                      # the light sensor needs a moment again
            self.light_normal = None
        self.robot_status = f"ANNOYED — {mem.clip.replace('-', ' ').replace('.mp3', '')}"

    BEHAVIORS = {IDLE: idle, SEARCH: search, APPROACH: approach,
                 BLOCKED: blocked, STARTLED: startled, GREET: greet, ANNOYED: annoyed}

    def run_behavior(self, state, toy, mem):
        self.BEHAVIORS[state](self, toy, mem)

    # ------------------------------------------------------------------------
    # Transitions: (current state, sensors) -> next state
    # ------------------------------------------------------------------------
    @staticmethod
    def lookup_next_state(state, s):
        both_seen = s.arthur is not None and s.lenny is not None
        if state == IDLE:
            if s.go:                                   return SEARCH, "Go pressed"
            if s.petted:                               return ANNOYED, "petted"
            return IDLE, None
        if state == SEARCH:
            if s.stop:                                 return IDLE, "Stop pressed"
            if s.petted:                               return ANNOYED, "petted"
            if both_seen:                              return APPROACH, "camera sees Arthur and Lenny"
            return SEARCH, None
        if state == APPROACH:
            if s.stop:                                 return IDLE, "Stop pressed"
            if s.bumped:                               return STARTLED, "collision"
            if not both_seen:                          return SEARCH, "lost sight of " + ("Arthur" if s.arthur is None else "Lenny")
            if s.gap_px <= base.ARRIVE_GAP_PX:         return GREET, "next to Lenny"
            if s.path is None:                         return BLOCKED, "no route"
            return APPROACH, None
        if state == BLOCKED:
            if s.stop:                                 return IDLE, "Stop pressed"
            if s.bumped:                               return STARTLED, "collision"
            if s.petted:                               return ANNOYED, "petted"
            if not both_seen:                          return SEARCH, "lost sight of " + ("Arthur" if s.arthur is None else "Lenny")
            if s.path is not None:                     return APPROACH, "route found"
            return BLOCKED, None
        if state == STARTLED:
            if s.bumped:                               return STARTLED, "bumped again"
            if s.time_in_state > STARTLED_SETTLE_SEC:
                if both_seen:                          return APPROACH, "settled"
                return SEARCH, "settled, can't see Lenny"
            return STARTLED, None
        if state == GREET:
            if s.stop:                                 return IDLE, "Stop pressed"
            if s.petted:                               return ANNOYED, "petted"
            if s.time_in_state > GREET_SEC:            return DONE, "line finished"
            return GREET, None
        if state == ANNOYED:
            if s.time_in_state > ANNOYED_MIN_SEC:      # let him finish grumbling first
                if s.petted:                           return ANNOYED, "petted again"
                if s.running:                          return SEARCH, "calmed down, back to finding Lenny"
                return IDLE, "calmed down"
            return ANNOYED, None
        return DONE, None

    # ------------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------------
    def run_state_machine(self, toy):
        self.state, mem = IDLE, Memory()
        print(f"[{time.strftime('%H:%M:%S')}] start in {self.state}")
        while self.state != DONE and not self.quit.is_set():
            self.run_behavior(self.state, toy, mem)
            mem.entered = False
            time.sleep(TICK_SEC)
            mem.sensors = self.read_sensors(mem)
            nxt, why = self.lookup_next_state(self.state, mem.sensors)
            if why:                                    # a transition fired (maybe back into the same state)
                print(f"[{time.strftime('%H:%M:%S')}] {self.state} --{why}--> {nxt}")
                self.state, mem.entered, mem.entered_at = nxt, True, time.time()
        self._stop(toy, mem)

    def control_loop(self, toy):
        if toy is not None:
            af.enable_collisions(toy)
            af.stream_sensors(toy, ("ambient_light",), 150)
        while not self.quit.is_set():
            self.run_state_machine(toy)
            if self.quit.is_set():
                break
            self.running = False
            print(f"[{time.strftime('%H:%M:%S')}] DONE — starting over in IDLE")


if __name__ == "__main__":
    root = tk.Tk()
    ArthurLennyStates(root)
    root.mainloop()
