"""A* path planning for Arthur's exit.

The floor is a grid of CELL_CM squares, drawn as text in MAP below. The real
objects on the floor only have to match the map — no maze needed.

  .  free floor
  #  obstacle the planner KNOWS about (put a book/shoe there)
  h  hidden obstacle: a real object the planner does NOT know about. Arthur
     only finds it by bumping into it (collision sensor), then marks that
     square blocked and replans. In --sim, bumps are simulated here.
  A  Arthur's start square (where he sits when you press 'x' to calibrate)
  E  the exit (a sticky note on the floor)
  P  where you stand. Squares near P cost extra for a CALM Arthur, so he
     gives you space; an ANGRY Arthur ignores that and cuts right past you.

Orientation: the TOP row is toward you / the camera (Arthur's heading 0),
right is heading 90. Coordinates come from the BOLT's locator (wheel
encoders), in cm from where Arthur was when you pressed 'x'.
"""
import heapq
import math

import cv2
import numpy as np

CELL_CM = 20

MAP = [
    "E...PP..",   # <- toward you and the camera
    "........",
    "..#.....",
    "..#..A..",
    "..h.....",
    "........",
]

SOCIAL_RADIUS = 2.5         # in cells: how far the "personal space" around P reaches
SOCIAL_WEIGHT = {"calm": 8.0, "angry": 0.0}   # extra cost per step inside it, at its center

REACH_CM = 8                # waypoint counts as reached within this distance


# ----------------------------------------------------------------------------
# Map
# ----------------------------------------------------------------------------
class GridMap:
    def __init__(self, rows=MAP):
        self.rows, self.cols = len(rows), len(rows[0])
        self.blocked, self.hidden, self.person = set(), set(), []
        self.discovered = set()          # blocked squares found by bumping into them
        self.start = self.exit = None
        for r, line in enumerate(rows):
            for c, ch in enumerate(line):
                if ch == "#": self.blocked.add((c, r))
                elif ch == "h": self.hidden.add((c, r))
                elif ch == "A": self.start = (c, r)
                elif ch == "E": self.exit = (c, r)
                elif ch == "P": self.person.append((c, r))
        assert self.start and self.exit, "MAP needs an A (start) and an E (exit)"

    def in_bounds(self, cell):
        c, r = cell
        return 0 <= c < self.cols and 0 <= r < self.rows

    def free(self, cell):
        return self.in_bounds(cell) and cell not in self.blocked and cell not in self.discovered

    # cm (locator, origin at A, +y toward the person) <-> grid cell
    def cell_to_cm(self, cell):
        c, r = cell
        return ((c - self.start[0]) * CELL_CM, (self.start[1] - r) * CELL_CM)

    def cm_to_cell(self, xy):
        x, y = xy
        return (self.start[0] + round(x / CELL_CM), self.start[1] - round(y / CELL_CM))

    def social_cost(self, cell, mode):
        w = SOCIAL_WEIGHT[mode]
        if not w or not self.person:
            return 0.0
        d = min(math.dist(cell, p) for p in self.person)
        return w * max(0.0, SOCIAL_RADIUS - d) / SOCIAL_RADIUS


# ----------------------------------------------------------------------------
# A*
# ----------------------------------------------------------------------------
NEIGHBORS = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]


def astar(gmap, start, goal, mode="calm"):
    """Shortest path from start to goal (lists of cells), 8-connected, no
    cutting corners past obstacles. Step cost = distance + social cost of the
    square entered. Heuristic = straight-line distance (admissible, since
    every step costs at least its length). Returns None if unreachable."""
    open_heap = [(math.dist(start, goal), 0.0, start)]
    came_from = {start: None}
    g = {start: 0.0}
    while open_heap:
        _, cost, cur = heapq.heappop(open_heap)
        if cur == goal:
            path = []
            while cur is not None:
                path.append(cur)
                cur = came_from[cur]
            return path[::-1]
        if cost > g[cur]:
            continue                     # stale heap entry
        for dc, dr in NEIGHBORS:
            nxt = (cur[0] + dc, cur[1] + dr)
            if not gmap.free(nxt):
                continue
            if dc and dr and not (gmap.free((cur[0] + dc, cur[1])) and gmap.free((cur[0], cur[1] + dr))):
                continue                 # don't squeeze diagonally between two obstacles
            new_cost = cost + math.hypot(dc, dr) + gmap.social_cost(nxt, mode)
            if new_cost < g.get(nxt, math.inf):
                g[nxt] = new_cost
                came_from[nxt] = cur
                heapq.heappush(open_heap, (new_cost + math.dist(nxt, goal), new_cost, nxt))
    return None


def simplify(path):
    """Keep only the squares where the direction changes (fewer, longer legs)."""
    if len(path) <= 2:
        return path[:]
    out = [path[0]]
    for prev, cur, nxt in zip(path, path[1:], path[2:]):
        if (cur[0] - prev[0], cur[1] - prev[1]) != (nxt[0] - cur[0], nxt[1] - cur[1]):
            out.append(cur)
    out.append(path[-1])
    return out


# ----------------------------------------------------------------------------
# Following a plan
# ----------------------------------------------------------------------------
class PathFollower:
    """Plans from Arthur's current position to the exit and steers him along
    it, one waypoint at a time, using the locator."""

    def __init__(self, gmap, mode):
        self.gmap, self.mode = gmap, mode
        self.path, self.waypoints, self.i = [], [], 0
        self.arrived = False
        self.replans = 0

    def plan(self, xy):
        start = self.gmap.cm_to_cell(xy)
        if not self.gmap.in_bounds(start):
            start = (min(max(start[0], 0), self.gmap.cols - 1), min(max(start[1], 0), self.gmap.rows - 1))
        self.gmap.discovered.discard(start)      # never plan from "inside" an obstacle
        path = astar(self.gmap, start, self.gmap.exit, self.mode)
        if path is None:
            print("   A*: no path to the exit!")
            self.path, self.waypoints = [], []
            return False
        self.path = path
        self.waypoints = [self.gmap.cell_to_cm(c) for c in simplify(path)[1:]] or [self.gmap.cell_to_cm(path[-1])]
        self.i, self.arrived = 0, False
        print(f"   A* ({self.mode}): {len(path) - 1} steps, route {' -> '.join(f'{c}' for c in simplify(path))}")
        return True

    def heading_from(self, xy):
        """Heading to drive now (0 = toward the person, 90 = right), or None
        once the exit is reached."""
        while self.i < len(self.waypoints) and math.dist(xy, self.waypoints[self.i]) < REACH_CM:
            self.i += 1
        if self.i >= len(self.waypoints):
            self.arrived = True
            return None
        tx, ty = self.waypoints[self.i]
        return math.degrees(math.atan2(tx - xy[0], ty - xy[1])) % 360

    def on_bump(self, xy, heading):
        """Arthur hit something the map didn't have: block the square just
        ahead of him, so the next plan goes around it."""
        ahead = (xy[0] + 0.6 * CELL_CM * math.sin(math.radians(heading)),
                 xy[1] + 0.6 * CELL_CM * math.cos(math.radians(heading)))
        cell = self.gmap.cm_to_cell(ahead)
        if cell == self.gmap.cm_to_cell(xy) or cell == self.gmap.exit or not self.gmap.in_bounds(cell):
            return None
        self.gmap.discovered.add(cell)
        self.replans += 1
        print(f"   A*: bumped into something at square {cell}, marking it blocked")
        return cell

    def sim_hits_hidden(self, xy, heading):
        """--sim only: would Arthur's front touch a hidden obstacle right now?"""
        front = (xy[0] + 0.4 * CELL_CM * math.sin(math.radians(heading)),
                 xy[1] + 0.4 * CELL_CM * math.cos(math.radians(heading)))
        cell = self.gmap.cm_to_cell(front)
        return cell in self.gmap.hidden and cell not in self.gmap.discovered


# ----------------------------------------------------------------------------
# Drawing the map window
# ----------------------------------------------------------------------------
PX = 70   # pixels per square


def render(gmap, follower=None, xy=None, heading=0, mode="calm", show_hidden=True):
    h, w = gmap.rows * PX, gmap.cols * PX
    img = np.full((h + 40, w, 3), 30, np.uint8)

    def center(cell):
        return (cell[0] * PX + PX // 2, cell[1] * PX + PX // 2)

    def cm_to_px(p):
        c = gmap.start[0] + p[0] / CELL_CM
        r = gmap.start[1] - p[1] / CELL_CM
        return (int(c * PX + PX / 2), int(r * PX + PX / 2))

    for r in range(gmap.rows):
        for c in range(gmap.cols):
            x0, y0 = c * PX, r * PX
            cell = (c, r)
            color = (45, 45, 45)
            if mode == "calm":
                sc = gmap.social_cost(cell, "calm") / max(SOCIAL_WEIGHT["calm"], 1e-6)
                if sc > 0:
                    color = (int(45 + 90 * sc), 45, 45)        # personal-space tint (blue)
            if cell in gmap.blocked:
                color = (110, 110, 110)
            if cell in gmap.discovered:
                color = (40, 40, 190)
            cv2.rectangle(img, (x0 + 1, y0 + 1), (x0 + PX - 2, y0 + PX - 2), color, -1)
            if cell in gmap.hidden and cell not in gmap.discovered and show_hidden:
                cv2.putText(img, "?", (x0 + PX // 2 - 8, y0 + PX // 2 + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (90, 90, 90), 2)

    for p in gmap.person:
        cv2.putText(img, "P", (center(p)[0] - 9, center(p)[1] + 9), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 200, 120), 2)
    ex = center(gmap.exit)
    cv2.rectangle(img, (ex[0] - PX // 2 + 4, ex[1] - PX // 2 + 4), (ex[0] + PX // 2 - 4, ex[1] + PX // 2 - 4), (0, 200, 0), 3)
    cv2.putText(img, "EXIT", (ex[0] - 22, ex[1] + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 1)

    if follower and follower.path:
        pts = [center(c) for c in follower.path]
        for a, b in zip(pts, pts[1:]):
            cv2.line(img, a, b, (0, 220, 255), 3)
        for wp in follower.waypoints[follower.i:]:
            cv2.circle(img, cm_to_px(wp), 5, (0, 220, 255), -1)

    if xy is not None:
        p = cm_to_px(xy)
        cv2.circle(img, p, 12, (0, 120, 255), -1)
        tip = (int(p[0] + 22 * math.sin(math.radians(heading))), int(p[1] - 22 * math.cos(math.radians(heading))))
        cv2.line(img, p, tip, (255, 255, 255), 2)

    label = f"A* exit plan ({mode})"
    if follower:
        label += f"   replans: {follower.replans}" + ("   ARRIVED" if follower.arrived else "")
    cv2.putText(img, label, (8, h + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)
    return img


if __name__ == "__main__":
    # quick look at both plans:  python arthur_planner.py
    for mode in ("calm", "angry"):
        gm = GridMap()
        f = PathFollower(gm, mode)
        f.plan((0, 0))
        for r in range(gm.rows):
            print("   " + "".join(
                "*" if (c, r) in f.path and MAP[r][c] == "." else MAP[r][c] for c in range(gm.cols)))
        print()
