"""Debug draw API (VP-07): `ctx.draw.line / arrow / point / text / frame` from user code, plus
point clouds (VP-08) and covariance ellipsoids (VP-09), and overlays on camera images (ML-06:
`box2d`, `detections`, `heatmap`), which the Cameras panel draws on that camera's feed.

Draws are recorded in the sim process and shown by the viewport. A controller's draws last
until that controller runs again (D-089), unless `persist=True`; `clear()` removes persistent
draws. Headless runs record into the same list, so scene code behaves the same with or without
a viewport (and costs a list append per call).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

Kind = Literal["line", "arrow", "point", "text", "frame", "cloud", "ellipsoid", "box2d", "heatmap"]
CAMERA_KINDS = ("box2d", "heatmap")  # ML-06: drawn on a camera image, not in the 3D view
DEFAULT_COLOR = "accent"  # a theme token; any color name or "#rrggbb" also works


@dataclass(frozen=True)
class Draw:
    kind: Kind
    # line/arrow: 2 points, point/text: 1, frame: 4 (origin, then x, y, z axis ends)
    points: tuple[tuple[float, float, float], ...]
    color: str
    size: float  # line width (px), point size (px), text size (pt), or frame axis length (m)
    text: str = ""
    # cloud: the (N, 3) float32 points; ellipsoid: the 3x3 matrix whose columns are the
    # semi-axes (sigma-scaled), centered on points[0]
    data: np.ndarray | None = field(default=None, compare=False)
    # box2d / heatmap (ML-06): the camera stream they are drawn on, e.g. "ego.cam0". A box2d's
    # points are its corners in image pixels (x right, y down); a heatmap's one point is
    # (lo, hi, alpha) and its data the (H, W) map, stretched over the image.
    camera: str = ""


def _p(v: Sequence[float] | np.ndarray) -> tuple[float, float, float]:
    a = np.asarray(v, dtype=np.float64).reshape(-1)
    if a.shape not in ((2,), (3,)):
        raise ValueError(f"a point needs 2 or 3 coordinates, got {a.shape}")
    return (float(a[0]), float(a[1]), float(a[2]) if len(a) == 3 else 0.0)


def ellipsoid_axes(cov: Sequence[Sequence[float]] | np.ndarray, sigma: float) -> np.ndarray:
    """Semi-axes (as columns) of the `sigma` level set of a 3x3 covariance (VP-09):
    the eigenvectors scaled by sigma * sqrt(eigenvalue). Negative eigenvalues (round-off in a
    filter's P) count as 0."""
    c = np.asarray(cov, dtype=np.float64)
    if c.shape != (3, 3):
        raise ValueError(f"a covariance must be 3x3, got shape {c.shape}")
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    vals, vecs = np.linalg.eigh(0.5 * (c + c.T))
    return vecs * (sigma * np.sqrt(np.clip(vals, 0.0, None)))


def _camera(name: str) -> str:
    if not isinstance(name, str) or not name:
        raise ValueError("a camera overlay needs the camera's stream name, e.g. 'ego.cam0'")
    return name


@dataclass
class DrawList:
    """Live draws: each owner's latest ones plus persistent ones. `snapshot()` is what the
    viewport shows. An owner is a controller (its draws are replaced when it runs again,
    D-089); draws made outside a controller last one tick."""

    persistent: list[Draw] = field(default_factory=list)
    _owned: dict[object, list[Draw]] = field(default_factory=dict)
    _owner: object = None

    @property
    def transient(self) -> list[Draw]:
        return [d for items in self._owned.values() for d in items]

    def begin(self, owner: object) -> None:
        """Start `owner`'s draws for this call: its previous ones are dropped."""
        self._owner = owner
        self._owned[owner] = []

    def end(self) -> None:
        self._owner = None

    def _add(self, d: Draw, persist: bool) -> None:
        if persist:
            self.persistent.append(d)
        else:
            self._owned.setdefault(self._owner, []).append(d)

    def line(
        self,
        a: Sequence[float],
        b: Sequence[float],
        *,
        color: str = DEFAULT_COLOR,
        width: float = 2.0,
        persist: bool = False,
    ) -> None:
        self._add(Draw("line", (_p(a), _p(b)), color, width), persist)

    def arrow(
        self,
        a: Sequence[float],
        b: Sequence[float],
        *,
        color: str = DEFAULT_COLOR,
        width: float = 2.0,
        persist: bool = False,
    ) -> None:
        self._add(Draw("arrow", (_p(a), _p(b)), color, width), persist)

    def point(
        self,
        p: Sequence[float],
        *,
        color: str = DEFAULT_COLOR,
        size: float = 8.0,
        persist: bool = False,
    ) -> None:
        self._add(Draw("point", (_p(p),), color, size), persist)

    def text(
        self,
        p: Sequence[float],
        text: str,
        *,
        color: str = "text.primary",
        size: float = 11.0,
        persist: bool = False,
    ) -> None:
        self._add(Draw("text", (_p(p),), color, size, str(text)), persist)

    def frame(self, pose: np.ndarray, *, scale: float = 0.1, persist: bool = False) -> None:
        """RGB axes (x red, y green, z blue) of a 4x4 pose."""
        pose = np.asarray(pose, dtype=np.float64)
        o = pose[:3, 3]
        pts = (_p(o), *(_p(o + scale * pose[:3, i]) for i in range(3)))
        self._add(Draw("frame", pts, "frame", scale), persist)

    def points(
        self,
        cloud: Sequence[Sequence[float]] | np.ndarray,
        *,
        color: str = DEFAULT_COLOR,
        size: float = 2.0,
        persist: bool = False,
    ) -> None:
        """A point cloud (VP-08): an (N, 3) array, e.g. a lidar scan's `points`."""
        a = np.asarray(cloud, dtype=np.float32)
        if a.size == 0:
            a = a.reshape(0, 3)
        if a.ndim != 2 or a.shape[1] != 3:
            raise ValueError(f"a point cloud is an (N, 3) array, got shape {a.shape}")
        self._add(Draw("cloud", (), color, size, data=a), persist)

    def ellipsoid(
        self,
        center: Sequence[float],
        cov: Sequence[Sequence[float]] | np.ndarray,
        *,
        sigma: float = 3.0,
        color: str = DEFAULT_COLOR,
        persist: bool = False,
    ) -> None:
        """The `sigma` covariance ellipsoid of a 3x3 covariance around `center` (VP-09)."""
        self._add(
            Draw("ellipsoid", (_p(center),), color, sigma, data=ellipsoid_axes(cov, sigma)),
            persist,
        )

    # ---- ML-06: overlays on a camera image (shown by the Cameras panel) ------------------
    def box2d(
        self,
        camera: str,
        box: Sequence[float] | np.ndarray,
        *,
        label: str = "",
        color: str = DEFAULT_COLOR,
        width: float = 2.0,
        persist: bool = False,
    ) -> None:
        """A box on `camera`'s image: `box` is (x0, y0, x1, y1) in image pixels, origin at the
        top-left (the layout detectors return). `label` is drawn on the box's top edge."""
        b = np.asarray(box, dtype=np.float64).reshape(-1)
        if b.shape != (4,):
            raise ValueError(f"a box is (x0, y0, x1, y1), got {b.shape}")
        x0, y0, x1, y1 = (float(v) for v in b)
        pts = ((min(x0, x1), min(y0, y1), 0.0), (max(x0, x1), max(y0, y1), 0.0))
        self._add(Draw("box2d", pts, color, width, str(label), camera=_camera(camera)), persist)

    def detections(
        self,
        camera: str,
        boxes: Sequence[Sequence[float]] | np.ndarray,
        labels: Sequence[str] | None = None,
        scores: Sequence[float] | np.ndarray | None = None,
        *,
        min_score: float = 0.0,
        color: str = DEFAULT_COLOR,
        width: float = 2.0,
    ) -> None:
        """A detector's output on `camera`: (N, 4) boxes (x0, y0, x1, y1 pixels), optional
        class labels and scores ("car 0.91"); boxes scoring below `min_score` are skipped."""
        b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        n = len(b)
        if labels is not None and len(labels) != n:
            raise ValueError(f"{n} boxes but {len(labels)} labels")
        sc = None if scores is None else np.asarray(scores, dtype=np.float64).reshape(-1)
        if sc is not None and len(sc) != n:
            raise ValueError(f"{n} boxes but {len(sc)} scores")
        for i in range(n):
            if sc is not None and sc[i] < min_score:
                continue
            parts = ([str(labels[i])] if labels is not None else []) + (
                [f"{sc[i]:.2f}"] if sc is not None else []
            )
            self.box2d(camera, b[i], label=" ".join(parts), color=color, width=width)

    def heatmap(
        self,
        camera: str,
        values: Sequence[Sequence[float]] | np.ndarray,
        *,
        alpha: float = 0.5,
        lo: float | None = None,
        hi: float | None = None,
        persist: bool = False,
    ) -> None:
        """An (H, W) map over `camera`'s image (e.g. a class activation map), stretched to the
        image and coloured on viridis from `lo` to `hi` (default: the map's own range)."""
        a = np.asarray(values, dtype=np.float32)
        if a.ndim != 2 or a.size == 0:
            raise ValueError(f"a heatmap is an (H, W) array, got shape {a.shape}")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1")
        finite = a[np.isfinite(a)]
        lo_ = float(lo) if lo is not None else float(finite.min()) if finite.size else 0.0
        hi_ = float(hi) if hi is not None else float(finite.max()) if finite.size else 1.0
        pts = ((lo_, hi_, float(alpha)),)
        self._add(Draw("heatmap", pts, "", float(alpha), data=a, camera=_camera(camera)), persist)

    def clear(self) -> None:
        """Remove persistent draws too."""
        self._owned.clear()
        self.persistent.clear()

    def new_tick(self) -> None:
        """Drop draws made outside controllers (they last one tick)."""
        self._owned.pop(None, None)

    def snapshot(self) -> list[Draw]:
        return [*self.persistent, *self.transient]
