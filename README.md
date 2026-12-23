# Video-based table occupancy and service-delay prototype

This prototype estimates whether a designated table area is occupied and records transitions between occupied and empty states. It compares two ways of detecting activity: person detection with YOLOv8n and motion detection using OpenCV MOG2.

The state machine requires several consecutive frames to confirm a transition. It then measures the interval from a confirmed departure to a confirmed subsequent approach. This is an occupancy-based proxy, not a classifier of cleaning activity or staff identity.

## Running

```bash
python -m pip install -r requirements.txt
python main.py --demo
```

The demo generates synthetic video and uses MOG2 without downloading model weights.

For a real video with interactive region selection:

```bash
python main.py --video input.mp4 --roi --yolo --output output.mp4
```

The YOLO option uses pretrained weights and may download them on the first run. Omit `--yolo` to use the background-subtraction detector.

## Outputs

- Annotated video with the selected region and state.
- `events.csv` with confirmed events and timestamps when any events are detected.
- `report.txt` with a summary and mean delay, if available.
- `problem_frame.jpg` with the first confirmed empty transition.

## Limitations

This is a proof of concept for one fixed region. MOG2 detects motion rather than people, and the proxy delay does not distinguish guests from staff. Thresholds depend on the scene and frame rate. There is no labelled evaluation dataset or validated detection score in this repository.
