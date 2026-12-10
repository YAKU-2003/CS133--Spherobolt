# Assignment 3: Closed-Loop Behavior (State Machine)

Arthur finds his friend Lenny (a yellow sponge ball) on the floor and greets
him. An overhead camera closes the loop: every 0.1 s Arthur senses (camera,
collisions, light sensor), decides (an 8-state machine plus A* planning) and
acts (drives, speaks).

- **Write-up:** [CS133_Assignment3_Closed_Loop.docx](CS133_Assignment3_Closed_Loop.docx)
- **State diagram:** [state_machine_diagram.png](state_machine_diagram.png)
  (drawn by [state_diagram.py](state_diagram.py))
- **Video:** add link

## States

IDLE, SEARCH, APPROACH, BLOCKED, STARTLED, GREET, ANNOYED, DONE (terminal).
Transitions come from the camera, collision detection, the ambient light
sensor, timers and the Go/Stop buttons. See the write-up for the full table.

## Code

| Script | Role |
|---|---|
| [`src/arthur_lenny_states.py`](../src/arthur_lenny_states.py) | The state machine: one function per state, `lookup_next_state`, main loop |
| [`src/arthur_finds_lenny.py`](../src/arthur_finds_lenny.py) | Camera tracking, A* planner, calibration, camera-lag compensation |
| [`src/lenny_finder.py`](../src/lenny_finder.py) | Camera picker and Lenny detection |
| [`src/arthur_fast.py`](../src/arthur_fast.py) | Low-latency Bluetooth, collision fix |
| [`src/arthur_annoyed.py`](../src/arthur_annoyed.py) | Petting detection (stand-alone demo) |

## Running

From `src/`, with Arthur shaken awake and the camera looking down at the floor:

```
python arthur_lenny_states.py
```

Pick the camera, check that Arthur (red) and Lenny (yellow) are circled, and
press "Go find Lenny". Blue, white or black objects are obstacles.

To redraw the diagram: `python assignment3_closed_loop/state_diagram.py`.
