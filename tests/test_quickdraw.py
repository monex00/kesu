import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
from quickdraw import category, drawing, first
from strokes import StrokeFile, save_strokes


def line(key, recognized=True, xs=((10, 110, 110), (60, 60)), ys=((20, 20, 70), (20, 70))):
    return json.dumps({"word": "box", "recognized": recognized, "key_id": str(key), "drawing": [[list(x), list(y)] for x, y in zip(xs, ys)]})


def test_a_drawing_is_scaled_so_its_longer_side_is_one_and_keeps_y_down():
    d = drawing(line(7))
    p = np.concatenate(d["strokes"])
    assert d["id"] == "quickdraw/7" and d["label"] == "box"
    assert np.allclose(p.min(0), 0) and np.isclose(np.ptp(p, 0).max(), 1) and np.isclose(np.ptp(p[:, 1]), 0.5)
    assert d["strokes"][0][2, 1] > d["strokes"][0][0, 1]  # the third point is below the first, as in the picture


def test_only_recognized_drawings_big_enough_to_scale_are_kept():
    lines = [line(1, recognized=False), line(2), line(3, xs=((5, 5),), ys=((5, 6),)), line(4), line(5)]
    assert [d["id"] for d in first(lines, 2)] == ["quickdraw/2", "quickdraw/4"]


def test_a_cached_category_is_read_back_without_the_network(tmp_path):
    with open(tmp_path / "box.ndjson", "w") as f:
        f.write("\n".join(line(k) for k in range(5)) + "\n")
    got = category("box", 3, str(tmp_path))
    save_strokes(got, str(tmp_path / "q.sketch.parquet"))
    f = StrokeFile(str(tmp_path / "q.sketch.parquet"))
    assert len(f) == 3 and [f.tables["label"][j] for j in f.cols["label"]] == ["box"] * 3
