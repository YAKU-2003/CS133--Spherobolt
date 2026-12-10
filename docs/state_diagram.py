"""Draws docs/state_machine_diagram.png for src/arthur_lenny_states.py.

Run from the project root:   python docs/state_diagram.py
"""
import os

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "state_machine_diagram.png")
W, H = 3.6, 1.9                     # state box size
INK, STOP_INK = "#333333", "#7a4fb0"

# name: (center x, center y, behavior, fill)
STATES = {
    "IDLE":     (2.0, 7.0, "stop, glow red,\nwait for the user", "#e8eef7"),
    "SEARCH":   (8.0, 7.0, "stop; wait until the\ncamera sees Arthur\nand Lenny", "#e8eef7"),
    "APPROACH": (14.0, 7.0, "drive the A* route\naround obstacles\ntoward Lenny", "#e3f2e1"),
    "GREET":    (21.5, 7.0, "stop, say\n\"hey Lenny\"", "#e3f2e1"),
    "DONE":     (27.0, 7.0, "run is over\n(terminal state)", "#dddddd"),
    "STARTLED": (14.0, 12.0, "flinch backwards\nfrom the hit,\nthen settle", "#fbe3e1"),
    "BLOCKED":  (14.0, 2.0, "stop; keep re-planning\nA* until a route opens", "#fff2d6"),
    "ANNOYED":  (5.4, 2.0, "grumble a line\n(\"you're annoying me\"),\nshake head in place", "#fbe3e1"),
}

# (points of a right-angled path, label, label position, color)
EDGES = [
    ([(3.8, 7.35), (6.2, 7.35)], "Go pressed", (5.0, 7.75)),
    ([(6.2, 6.65), (3.8, 6.65)], "Stop pressed", (5.0, 6.25)),
    ([(9.8, 7.4), (12.2, 7.4)], "camera sees\nArthur + Lenny", (11.0, 8.15)),
    ([(12.2, 6.6), (9.8, 6.6)], "lost sight of\nArthur or Lenny", (11.0, 5.85)),
    ([(15.8, 7.0), (19.7, 7.0)], "gap to Lenny\n≤ 25 px", (18.1, 6.3)),
    ([(23.3, 7.0), (25.2, 7.0)], "line finished\n(3 s)", (24.25, 7.75)),
    ([(13.4, 7.95), (13.4, 11.05)], "collision\n(accelerometer)", (12.2, 9.5)),
    ([(14.6, 11.05), (14.6, 7.95)], "settled 2 s,\nboth seen", (15.75, 9.5)),
    ([(12.2, 12.0), (8.0, 12.0), (8.0, 7.95)], "settled 2 s,\nLenny not seen", (10.1, 12.55)),
    ([(13.4, 6.05), (13.4, 2.95)], "A*: no route", (12.3, 4.5)),
    ([(14.6, 2.95), (14.6, 6.05)], "A*: route\nfound", (15.6, 4.5)),
    ([(15.8, 2.4), (17.0, 2.4), (17.0, 12.3), (15.8, 12.3)], "collision", (17.0, 10.0)),
    ([(12.2, 2.4), (9.4, 2.4), (9.4, 6.05)], "lost sight", (9.4, 4.0)),
    ([(12.2, 1.6), (7.2, 1.6)], "petted\n(light sensor)", (10.4, 1.05)),
    ([(21.5, 6.05), (21.5, -0.4), (5.0, -0.4), (5.0, 1.05)], "petted", (12.5, -0.4)),
    ([(0.8, 6.05), (0.8, 2.4), (3.6, 2.4)], "petted", (0.8, 4.4)),
    ([(3.75, 2.95), (3.75, 6.05)], "calmed 3.5 s,\nnot on a run", (2.35, 4.4)),
    ([(6.5, 6.05), (6.5, 2.95)], "petted", (6.5, 4.4)),
    ([(7.05, 2.95), (7.05, 6.05)], "calmed 3.5 s,\nmid-run", (8.15, 4.95)),
]
# self-loops: (state, label, side, x offset of the loop)
SELF = [("STARTLED", "collision again", "top", 0.0),
        ("ANNOYED", "petted again\n(after the line)", "bottom", -1.0)]
# "Stop pressed" from APPROACH / BLOCKED / GREET -> IDLE, as one dashed bus line
BUS_Y = 15.0
STOP_FEEDERS = [
    [(15.8, 7.6), (16.4, 7.6), (16.4, BUS_Y)],                  # APPROACH
    [(15.8, 1.6), (19.2, 1.6), (19.2, BUS_Y)],                  # BLOCKED
    [(21.5, 7.95), (21.5, BUS_Y)],                              # GREET
]


def draw_path(ax, pts, color=INK, lw=1.5, ls="-", arrowhead=True):
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, ls=ls, solid_capstyle="round")
    if arrowhead:
        ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=15,
                                     lw=lw, color=color, ls=ls, shrinkA=0, shrinkB=1))
    else:
        a, b = pts[-2], pts[-1]
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, ls=ls)


def label(ax, x, y, text, color="#1a1a1a"):
    ax.text(x, y, text, ha="center", va="center", fontsize=8.6, color=color, linespacing=1.1,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.95), zorder=5)


def main():
    fig, ax = plt.subplots(figsize=(18, 11.5))
    ax.set_xlim(-1.4, 29.1)
    ax.set_ylim(-2.1, 16.0)
    ax.set_aspect("equal")
    ax.axis("off")

    for name, (x, y, text, fill) in STATES.items():
        style = "round,pad=0.05,rounding_size=0.3"
        ax.add_patch(FancyBboxPatch((x - W / 2, y - H / 2), W, H, boxstyle=style, fc=fill,
                                    ec="#222222", lw=1.7, zorder=3))
        if name == "DONE":   # double border = terminal state
            ax.add_patch(FancyBboxPatch((x - W / 2 + 0.13, y - H / 2 + 0.13), W - 0.26, H - 0.26,
                                        boxstyle=style, fc="none", ec="#222222", lw=1.1, zorder=4))
        ax.text(x, y + 0.5, name, ha="center", va="center", fontsize=12.5, weight="bold", zorder=4)
        ax.text(x, y - 0.3, text, ha="center", va="center", fontsize=8.6, linespacing=1.12, zorder=4)

    # start marker
    ix, iy = STATES["IDLE"][:2]
    ax.plot(ix - W / 2 - 0.9, iy, "o", ms=11, color="#222222")
    draw_path(ax, [(ix - W / 2 - 0.8, iy), (ix - W / 2, iy)])
    ax.text(ix - W / 2 - 0.9, iy + 0.55, "start", ha="center", fontsize=8.5)

    for pts, text, (lx, ly) in EDGES:
        draw_path(ax, pts)
        label(ax, lx, ly, text)

    for name, text, side, dx in SELF:
        x, y = STATES[name][:2]
        s = 1 if side == "top" else -1
        p, q = (x + dx - 0.55, y + s * H / 2), (x + dx + 0.55, y + s * H / 2)
        ax.add_patch(FancyArrowPatch(p, q, connectionstyle=f"arc3,rad={-1.5 * s}", arrowstyle="-|>",
                                     mutation_scale=15, lw=1.5, color=INK))
        label(ax, x + dx + (2.0 if side == "top" else -1.6), y + s * (H / 2 + 0.55), text)

    for pts in STOP_FEEDERS:
        draw_path(ax, pts, color=STOP_INK, lw=1.4, ls="--", arrowhead=False)
    draw_path(ax, [(21.5, BUS_Y), (ix, BUS_Y), (ix, iy + H / 2)], color=STOP_INK, lw=1.4, ls="--")
    label(ax, 9.5, BUS_Y, "Stop pressed (from APPROACH, BLOCKED or GREET)", color="#5a2f90")

    ax.text(-1.2, -1.55,
            "Each tick (0.1 s): run the current state's behavior function, read the sensors, then "
            "lookup_next_state(state, sensors) picks the next state. With no trigger, the state stays the same.\n"
            "Sensors: overhead camera (positions of Arthur, Lenny, obstacles → A* route), BOLT collision "
            "detection, BOLT ambient light sensor (petting; only trusted while Arthur stands still), time in "
            "state, Go/Stop buttons.",
            fontsize=8.8, va="center", color="#333333", linespacing=1.4)
    ax.set_title("Arthur finds Lenny — state machine", fontsize=16, weight="bold", pad=2)
    fig.savefig(OUT, dpi=160, bbox_inches="tight", facecolor="white")
    print("saved", OUT)


if __name__ == "__main__":
    main()
