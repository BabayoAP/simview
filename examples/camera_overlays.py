"""Detections on a camera feed (ML-06): a toy obstacle detector boxes what it sees.

    simview run examples/camera_overlays.py --headless --duration 8

Open it in the app (File > Open Scene) and run it: the Cameras panel shows the front camera
with a labelled box around each obstacle the detector finds and a heatmap of how close it is.
Scrub the timeline and the boxes follow, because overlays are logged with the debug draws.

The detector is a small NumPy function on the camera's depth image so the example runs
anywhere. A real one (a PyTorch detector, say) is drawn the same way: call it on the frame, or
attach it with `scene.attach_model` and read `ctx.models[name]`, then pass what it returns to
`ctx.draw.detections(camera, boxes, labels, scores)` and `ctx.draw.heatmap(camera, cam_map)`.
"""

import numpy as np

import simview as sv
from simview.core.scene import Context

CAMERA = "car.cam0"
NEAR = 14.0  # m: obstacles closer than this are detected
MIN_HEIGHT = 0.25  # m above the ground: lower points are road


class Car(sv.Entity):
    """Drives straight along x at 2 m/s."""

    state_names = ("x", "y", "z", "vx", "yaw")

    def __init__(self) -> None:
        super().__init__(np.array([0.0, 0.0, 0.0, 2.0, 0.0]), name="car", integrator="euler")

    def derivative(self, t: float, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        return np.array([x[3] * np.cos(x[4]), x[3] * np.sin(x[4]), 0.0, 0.0, 0.0])


def detect(frame: sv.perception.Frame) -> dict:
    """Obstacle pixels (near and above the road), grouped into one box per run of columns.
    Returns boxes (x0, y0, x1, y1 pixels), labels, scores (closer = higher) and a closeness map."""
    depth = np.asarray(frame.depth, dtype=np.float64)
    h, w = depth.shape
    v, u = np.mgrid[0:h, 0:w]
    rays = np.linalg.inv(frame.K) @ np.stack([u.ravel(), v.ravel(), np.ones(u.size)])
    valid = np.isfinite(depth) & (depth > 0)
    pts = frame.pose[:3, :3] @ (rays * np.where(valid, depth, 0.0).ravel()) + frame.pose[:3, 3:4]
    mask = valid & (depth < NEAR) & (pts[2].reshape(h, w) > MIN_HEIGHT)
    closeness = np.where(mask, 1.0 - depth / NEAR, np.nan)
    boxes, scores = [], []
    cols = np.flatnonzero(mask.any(axis=0))
    if cols.size:
        runs = np.split(cols, np.flatnonzero(np.diff(cols) > 1) + 1)
        for run in runs:
            rows = np.flatnonzero(mask[:, run].any(axis=1))
            boxes.append((run[0], rows[0], run[-1] + 1, rows[-1] + 1))
            scores.append(float(np.nanmax(closeness[:, run])))
    return {
        "boxes": np.array(boxes, dtype=float).reshape(-1, 4),
        "labels": ["obstacle"] * len(boxes),
        "scores": np.array(scores),
        "closeness": closeness,
    }


scene = sv.Scene(dt=0.01, seed=0)
scene.add_ground()
scene.add_box("crate", (1.5, 1.5, 1.2), (9.0, 1.2, 0.6), static=True)
scene.add_box("wall", (1.0, 3.0, 2.0), (16.0, -2.5, 1.0), static=True)
car = scene.add_entity(Car())
car.attach(sv.perception.CameraRig.surround(n=1, width=96, height=72, rate=10))


@scene.controller()
def show_detections(t: float, state: dict, ctx: Context) -> None:
    frame = ctx.streams[CAMERA].latest()
    if frame is None:  # before the first camera frame
        return
    out = detect(frame)
    ctx.draw.heatmap(CAMERA, out["closeness"], alpha=0.45, lo=0.0, hi=1.0)
    ctx.draw.detections(CAMERA, out["boxes"], out["labels"], out["scores"], color="state.warning")
