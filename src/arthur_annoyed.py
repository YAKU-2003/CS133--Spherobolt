"""Arthur gets annoyed when you pet him. No camera, just Arthur.

The BOLT has a light sensor on top. Put your hand over Arthur (pet him) and
the light it sees changes sharply. When that lasts a moment, he grumbles one
of the annoyed lines and shakes his head:

  1st pet: "you're annoying me"
  2nd pet: "mind your own business"
  3rd pet and after: "this is not what I want to deal with right now, okay"

The window shows the live light reading, so you can see what your hand does
to it. If petting isn't noticed, lower "Sensitivity"; if he gets annoyed on
his own, raise it. "Reset normal light" re-measures the room.

Run from src/ (shake Arthur awake first):   python arthur_annoyed.py
"""
import threading
import time
import tkinter as tk
from tkinter import ttk

import arthur_fast as af                     # must come before any spherov2 import
from spherov2.sphero_edu import SpheroEduAPI
from spherov2.types import Color
from arthur_finds_lenny import say

ANNOYED_LINES = ["you-re-annoying-me.mp3", "mind-your-own-business.mp3",
                 "this-is-not-what-i-want-to-deal-with-right-now-okay.mp3"]
PET_CHANGE = 0.35               # default: light must differ from normal by 35% ...
PET_HOLD_SEC = 0.3              # ... for at least this long
BASELINE_FOLLOW = 0.05          # how quickly "normal light" follows slow changes
LIGHT_POLL_SEC = 0.3            # ask the robot directly if streaming gives nothing
SHAKE_DEG, SHAKES = 35, 2       # head shake: turn in place left/right
CALM_DOWN_SEC = 1.0             # pause after a line before he can be annoyed again
RED = Color(255, 0, 0)


class PetDetector:
    """Compares each light reading with a slowly-updated "normal" level."""

    def __init__(self):
        self.normal = None
        self.odd_since = None

    def reset(self):
        self.normal = self.odd_since = None

    def update(self, light, change_needed):
        """Returns (petted?, change as a fraction of normal)."""
        now = time.time()
        if self.normal is None:
            self.normal = light
        change = abs(light - self.normal) / max(self.normal, 1.0)
        if change > change_needed:
            self.odd_since = self.odd_since or now
        else:
            self.odd_since = None
            self.normal += BASELINE_FOLLOW * (light - self.normal)
        return self.odd_since is not None and now - self.odd_since >= PET_HOLD_SEC, change


class AnnoyedArthur:
    def __init__(self, root):
        self.root = root
        self.quit = threading.Event()
        self.detector = PetDetector()
        self.status = "Connecting to Arthur — shake him awake..."
        self.light = None
        self.change = 0.0
        self.count = 0
        self.need = PET_CHANGE          # copy of the slider, safe to read from the robot thread
        root.title("Arthur — don't pet him")

        f = ttk.Frame(root, padding=12)
        f.pack(fill="both")
        self.status_label = ttk.Label(f, text="", font=("Segoe UI", 13), wraplength=460)
        self.status_label.pack(anchor="w")
        self.light_label = ttk.Label(f, text="", font=("Consolas", 12))
        self.light_label.pack(anchor="w", pady=(10, 2))
        self.bar = ttk.Progressbar(f, length=460, maximum=100)
        self.bar.pack(anchor="w")
        ttk.Label(f, text="Change from normal light (petted when it passes the sensitivity line)").pack(anchor="w")

        row = ttk.Frame(f)
        row.pack(fill="x", pady=(12, 0))
        ttk.Label(row, text="Sensitivity:").pack(side="left")
        self.sensitivity = tk.DoubleVar(value=PET_CHANGE * 100)
        ttk.Scale(row, from_=10, to=80, variable=self.sensitivity, length=220).pack(side="left", padx=6)
        self.sens_label = ttk.Label(row, text="")
        self.sens_label.pack(side="left")
        ttk.Button(f, text="Reset normal light", command=self.detector.reset).pack(anchor="w", pady=(10, 0))

        root.protocol("WM_DELETE_WINDOW", self.close)
        threading.Thread(target=self.robot_thread, daemon=True).start()
        self.refresh()

    # --- window (Tk thread) ---
    def refresh(self):
        self.status_label.config(text=self.status)
        need = self.sensitivity.get()
        self.need = need / 100
        self.sens_label.config(text=f"{need:.0f}% change")
        if self.light is not None and self.detector.normal is not None:
            self.light_label.config(text=f"light {self.light:8.1f}    normal {self.detector.normal:8.1f}"
                                         f"    change {self.change * 100:5.1f}%")
            self.bar["value"] = min(100, self.change * 100)
        self.root.after(100, self.refresh)

    # --- robot (own thread) ---
    def read_light(self, b):
        v = b.get_luminosity()                        # streamed
        if v is None and time.time() - self._polled > LIGHT_POLL_SEC:
            self._polled = time.time()
            v = b.get_luminosity_direct()             # not streaming: ask directly
        if isinstance(v, dict):
            v = next(iter(v.values()))
        return None if v is None else float(v)

    def grumble(self, toy):
        line = ANNOYED_LINES[min(self.count, len(ANNOYED_LINES) - 1)]
        self.count += 1
        self.status = "ANNOYED — " + line.replace("-", " ").replace(".mp3", "")
        print(f"[{time.strftime('%H:%M:%S')}] petted (light {self.light:.0f}, "
              f"normal {self.detector.normal:.0f}) -> {line}")
        length = say(line)
        start = time.time()
        for _ in range(SHAKES):                        # shake his head
            for d in (SHAKE_DEG, -SHAKE_DEG):
                af.drive(toy, d, 0)
                time.sleep(0.2)
        af.drive(toy, 0, 0)
        time.sleep(max(0.0, length - (time.time() - start)) + CALM_DOWN_SEC)
        self.detector.reset()                         # re-measure normal light after moving

    def robot_thread(self):
        self._polled = 0.0
        try:
            toy = af.find_named_bolt()
            with SpheroEduAPI(toy) as b:
                af.speed_up(toy)
                af.stream_sensors(toy, ("ambient_light",), 150)
                for led in (b.set_main_led, b.set_front_led, b.set_back_led):
                    led(RED)
                af.drive(toy, 0, 0)
                self.status = f"Connected to {toy.name}. Pet him and see what happens."
                lights_at = time.time()
                while not self.quit.is_set():
                    time.sleep(0.1)
                    if time.time() - lights_at > 3:   # keep every LED red
                        for led in (b.set_main_led, b.set_front_led, b.set_back_led):
                            led(RED)
                        lights_at = time.time()
                    self.light = self.read_light(b)
                    if self.light is None:
                        self.status = "Connected, but no light readings yet..."
                        continue
                    petted, self.change = self.detector.update(self.light, self.need)
                    if petted:
                        self.grumble(toy)
                        self.status = "Calm again. Pet him again if you dare."
        except Exception as e:
            self.status = f"Robot error: {e}"

    def close(self):
        self.quit.set()
        time.sleep(0.3)
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    AnnoyedArthur(root)
    root.mainloop()
