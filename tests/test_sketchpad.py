import os
import sys

import numpy as np
import pytest

pytest.importorskip("anywidget")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import sketchpad


def test_the_pad_hands_the_model_its_frame_and_puts_the_answer_back_on_the_pad(monkeypatch):
    seen = {}

    def redraw(model, dataset, kept, text, seed, mark):
        seen.update(kept=kept, text=text, mark=mark)
        return [np.array([[0.0, 0.0], [0.5, 0.5]])]
    monkeypatch.setattr(sketchpad, "redraw", redraw)
    pad = sketchpad.Pad({"m": (None, None, True)})
    kept, gone = [[[100, 100], [150, 100], [200, 100]]], [[[100, 300], [200, 300]]]
    pad.ask = {"n": 1, "model": "m", "words": " cat ", "kept": kept, "gone": gone}
    assert seen["text"] == "cat" and seen["mark"] is True
    assert np.allclose(seen["kept"][0], [[-0.25, -0.5], [0.25, -0.5]])  # the erased ink still sets the frame; a straight line keeps its ends
    assert pad.answer["strokes"] == [[[150, 200], [250, 300]]]
    pad.ask = {"n": 2, "model": "absent", "words": "", "kept": [], "gone": []}
    assert pad.answer["strokes"] == [] and "KeyError" in pad.answer["note"]
