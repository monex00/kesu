import json

import numpy as np

from strokes import read_strokes, save_strokes
from tools import iam


def wave(x0, n=30, h=50.0):
    x = x0 + np.linspace(0, 120, n)
    return [{"x": float(a), "y": float(1000 - h * abs(np.sin(a / 20))), "ev": 1} for a in x]


def sample(user, labels, valid=True):
    points, segments = [], []
    for k, label in enumerate(labels):
        word = wave(200 * k) + wave(200 * k + 40, 5)
        word[0]["ev"], word[29]["ev"], word[30]["ev"], word[-1]["ev"] = 0, 2, 0, 2
        segments.append({"ocr_label": label, "ranges": [list(range(len(points), len(points) + len(word)))]})
        points += word
    return {"user_id": user, "word_form": "a01-000", "word_stroke": points, "wholeword_segments": segments, "is_word_segmentation_valid": valid}


def test_words_follow_the_scribetokens_ids_and_split_strokes_at_pen_events(tmp_path):
    path = tmp_path / "a01-000z-segmented-nonorm.json"
    json.dump({"sample0": sample(7, ["moon", "a/b: c", " "]), "sample1": sample(7, ["sun"], valid=False), "x": 1}, open(path, "w"))
    got = iam.words(str(path))
    assert [w["id"] for w in got] == ["a01-000z-segmented-nonorm-sample0-w0-moon", "a01-000z-segmented-nonorm-sample0-w1-a_b__c"]
    assert [w["label"] for w in got] == ["moon", "a/b: c"] and {w["writer"] for w in got} == {"iam7"}
    assert [len(s) for s in got[0]["strokes"]] == [30, 5] and got[0]["strokes"][0][0].tolist() == [0.0, 1000.0]


def test_a_writer_comes_out_on_the_shared_frame(tmp_path):
    group = [{"id": f"w{k}", "label": t, "writer": "iam7", "form": "a01-000", "strokes": [np.array([[p["x"], p["y"]] for p in wave(0, 60)])]}
             for k, t in enumerate(["moon", "sun", "same", "ever", "none", "mass"])]
    done = iam.one_writer(group)
    heights = [np.ptp(np.concatenate(w["strokes"])[:, 1]) for w in done]
    assert np.allclose(heights, 0.123, rtol=0.1) and [w["id"] for w in done] == [w["id"] for w in group]
    save_strokes(done, tmp_path / "t.hand.parquet", 2e-3, "words")
    back = read_strokes(tmp_path / "t.hand.parquet")
    assert [(r["id"], r["label"], r["writer"]) for r in back] == [(w["id"], w["label"], "iam7") for w in group]
