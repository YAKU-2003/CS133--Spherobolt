# Assignment 2: Social Interaction

Arthur (a Sphero BOLT with Arthur Morgan's personality) in a social interaction
with a person, with verbal and nonverbal behavior, deixis, joint attention and
turn-taking.

- **Write-up:** [CS133_Assignment2_Social_Interaction.docx](CS133_Assignment2_Social_Interaction.docx)
- **Video:** add link

## The two scenes

| Scene | Script | What it shows |
|---|---|---|
| 1. Meeting Arthur | [`src/arthur_follow_face.py`](../src/arthur_follow_face.py) | Gaze (turns to face you), proxemics (distance set by your honor), honor meter, antagonize gestures, petting |
| 2. Arthur and Lenny | [`src/arthur_finds_lenny.py`](../src/arthur_finds_lenny.py) | Deixis and joint attention on Lenny (yellow ball), social navigation with A*, "hey Lenny" |
| Gestures and faces (from Assignment 1) | [`src/pluto_final.py`](../src/pluto_final.py) | Greet/antagonize gestures, LED-matrix facial expressions, collision reactions |

Supporting modules in `src/`: `arthur_fast.py` (low-latency Bluetooth),
`arthur_perception.py` (gesture rules), `arthur_annoyed.py` (petting via the
light sensor), `lenny_finder.py` (camera picker and Lenny detection).

## Running

From `src/`, with Arthur shaken awake:

```
python arthur_follow_face.py     # Scene 1: camera low, behind Arthur, facing you
python arthur_finds_lenny.py     # Scene 2: camera overhead, looking at the floor
```

Setup and audio files: see the [main README](../README.md). The Lenny lines are
read from `~/Downloads/arthur_voice`.
