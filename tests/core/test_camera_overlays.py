"""ML-06: camera overlay draws (`ctx.draw.box2d / heatmap / detections`): validation, the IPC
payload, and that the 3D viewport leaves them to the Cameras panel."""

import numpy as np
import pytest

from simview.core.draw import DrawList
from simview.ipc import protocol as proto


def test_box2d_records_pixels_label_and_camera():
    d = DrawList()
    d.box2d("ego.cam0", (4, 6, 20, 18), label="car 0.91", color="#ff0000", width=3)
    (b,) = d.snapshot()
    assert b.kind == "box2d" and b.camera == "ego.cam0"
    assert b.points == ((4.0, 6.0, 0.0), (20.0, 18.0, 0.0))
    assert b.text == "car 0.91" and b.color == "#ff0000" and b.size == 3
    with pytest.raises(ValueError, match="x0, y0, x1, y1"):
        d.box2d("ego.cam0", (1, 2, 3))
    with pytest.raises(ValueError, match="camera"):
        d.box2d("", (0, 0, 1, 1))


def test_heatmap_keeps_a_2d_map_and_its_range():
    d = DrawList()
    m = np.arange(12, dtype=np.float64).reshape(3, 4)
    d.heatmap("ego.cam1", m, alpha=0.4)
    (h,) = d.snapshot()
    assert h.kind == "heatmap" and h.camera == "ego.cam1"
    assert h.data.dtype == np.float32 and h.data.shape == (3, 4)
    assert h.points == ((0.0, 11.0, 0.4),)  # lo, hi (default: the map's range), alpha
    d.heatmap("ego.cam1", m, lo=0.0, hi=1.0)
    assert d.snapshot()[1].points[0][:2] == (0.0, 1.0)
    with pytest.raises(ValueError, match=r"\(H, W\)"):
        d.heatmap("ego.cam1", np.zeros((2, 2, 3)))
    with pytest.raises(ValueError, match="alpha"):
        d.heatmap("ego.cam1", m, alpha=1.5)


def test_detections_label_boxes_and_drop_low_scores():
    d = DrawList()
    boxes = np.array([[0, 0, 5, 5], [10, 10, 20, 20], [1, 1, 2, 2]])
    d.detections(
        "ego.cam0", boxes, labels=["car", "ped", "cone"], scores=[0.9, 0.5, 0.1], min_score=0.3
    )
    got = d.snapshot()
    assert [g.text for g in got] == ["car 0.90", "ped 0.50"]
    d.clear()
    d.detections("ego.cam0", boxes[:1])  # no labels or scores: plain boxes
    assert d.snapshot()[0].text == ""
    with pytest.raises(ValueError, match="labels"):
        d.detections("ego.cam0", boxes, labels=["car"])


def test_payload_carries_the_camera_and_same_draws_sees_it():
    d = DrawList()
    d.box2d("ego.cam0", (0, 0, 4, 4))
    a = proto.draws_payload(d.snapshot())
    assert a[0][6] == "ego.cam0"
    d.clear()
    d.box2d("ego.cam1", (0, 0, 4, 4))
    b = proto.draws_payload(d.snapshot())
    assert proto.same_draws(a, a) and not proto.same_draws(a, b)


def test_viewport_geometry_ignores_camera_overlays():
    from simview.ui.viewport import model

    d = DrawList()
    d.box2d("ego.cam0", (0, 0, 4, 4), label="x")
    d.heatmap("ego.cam0", np.ones((2, 2)))
    g = model.draw_geometry(proto.draws_payload(d.snapshot()), "dark")
    assert not (g.lines or g.arrows or g.points or g.labels or g.clouds)
