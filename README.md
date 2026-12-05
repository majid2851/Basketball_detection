# Basketball Detection

Detect **players**, the **referee**, and the **ball** in a basketball video — each with a fixed color that stays consistent for the whole clip.

Built with **YOLOv11**, **ByteTrack**, and jersey-color classification in Python.

<p align="center">
  <img src="docs/preview.jpg" alt="Basketball detection preview" width="360" />
</p>

---

## What it does

| Role | Drawn as | How it is decided |
|------|----------|-------------------|
| **Red team** | Red box | Saturated red jersey on the torso |
| **White team** | Blue box *(label: WHITE)* | Bright / low-sat jersey; white shorts win over a red number |
| **Referee** | Yellow box | Grey / dark shirt + black pants |
| **Ball** | Orange circle | YOLO sports-ball class + orange HSV check, with a blob fallback |

Crowd, bench, and scoreboard heads are filtered out so only people on the floor are boxed.

---

## Quick start

```bash
# 1. Create a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Put your clip next to analyze.py (or pass --source)
#    The first run downloads yolo11s.pt automatically.

# 4. Run
python analyze.py --source your_game.mp4 --output output/analyzed.mp4
```

Optional flags:

```bash
python analyze.py --source game.mp4 --output output/analyzed.mp4 \
  --imgsz 1280 \
  --conf 0.15 \
  --device 0 \
  --stills output/spots \
  --still-every 120
```

| Flag | Default | Meaning |
|------|---------|---------|
| `--source` | `wwe.mp4` | Input video |
| `--output` | `output/wwe_analyzed.mp4` | Annotated video |
| `--model` | `yolo11s.pt` | Ultralytics detection weights |
| `--imgsz` | `1280` | Inference size (higher finds the ball more reliably) |
| `--conf` | `0.15` | Detector confidence |
| `--device` | GPU if available | `0`, `cpu`, or empty |
| `--stills` | — | Folder for jpeg snapshots |

---

## How it works

```
Video frame
    │
    ▼
YOLOv11 detect  ──►  person + sports ball
    │
    ▼
ByteTrack       ──►  stable track IDs across frames
    │
    ▼
Court filter    ──►  drop stands / bench / scoreboard
    │
    ▼
Jersey HSV      ──►  RED / WHITE / REFEREE
    │
    ▼
Ball check      ──►  orange crop or court blob
    │
    ▼
Overlay         ──►  fixed colors + legend
```

Jersey decisions use a **chest crop** and a **shorts crop**, not the whole box — so a big red number on a white jersey does not flip the team, and a grey referee with black pants stays yellow.

---

## Project layout

```
├── analyze.py              # CLI entry point
├── requirements.txt
├── trackers/
│   └── wwe_bytetrack.yaml  # ByteTrack settings
├── wwe_vision/
│   ├── basketball.py       # Detect → track → paint loop
│   ├── jersey.py           # Team / referee / ball color logic
│   └── ...
└── tests/
    ├── test_jersey.py
    └── test_pose_rules.py
```

---

## Tests

```bash
python -m unittest tests.test_jersey -q
```

---

## Requirements

- Python 3.10+
- CUDA GPU recommended (CPU works, slower)
- OpenCV, Ultralytics, NumPy, lap

---

## License

MIT — use it, fork it, ship it.
