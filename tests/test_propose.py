import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
from propose import XH, Proposer, Shapes, flags

LETTER = {"l": (-2.0, 0.0), "o": (-1.0, 0.0), "g": (-1.0, 1.0)}  # top and bottom of each letter, in x-heights


def ink(word, width=1.0):
    # one stroke a letter: a vertical zigzag from the letter's top to its bottom, one x-height wide
    strokes = []
    for k, c in enumerate(word):
        top, bottom = LETTER[c]
        t = np.linspace(0, 1, 12)
        strokes.append(np.c_[(k + 0.2 + 0.6 * t) * width * XH, (top + (bottom - top) * (t * 3 % 1)) * XH])
    return np.concatenate([np.c_[s, np.ones(len(s))] for s in strokes] + [[[0, 0, 0]]])


def rows():
    words = ["lo", "ol", "og", "go", "lol", "olo", "log", "gol", "logo", "goll"]
    return [{"label": w, "strokes": [ink(w)[:-1, :2][12 * k:12 * k + 12] for k in range(len(w))]} for w in words * 5]


def test_flags_find_ascenders_and_descenders_along_the_word():
    f, width = flags(ink("log"), relative=True)
    assert np.isclose(width, 2.6, atol=0.1)
    assert f[0, :3].any() and not f[0, -4:].any()  # the l at the start reaches up, the g at the end does not
    assert f[1, -3:].any() and not f[1, :3].any()  # the g reaches down, the l does not


def test_shapes_learn_which_letters_reach_up_and_down():
    s = Shapes(rows())
    up, down = s.p
    i = s.ix
    assert up[i["l"]] > 0.8 > 0.2 > up[i["o"]] and down[i["g"]] > 0.8 > 0.2 > down[i["l"]]
    assert ((s.width[[i["l"], i["o"], i["g"]]] > 0.7) & (s.width[[i["l"], i["o"], i["g"]]] < 1.0)).all()  # ink spans n - 0.4 letters


def test_the_word_with_the_right_shape_comes_first_when_frequencies_tie():
    words = ["log", "gol", "lol", "ooo", "ggg", "logo"]
    prop = Proposer(Shapes(rows()), words, np.zeros(len(words)))
    for w in ("log", "gol", "ggg"):
        assert prop.propose(ink(w), k=1)[0] == w
    assert prop.propose(ink("lo"), k=2, whole=False)[0] in ("log", "logo", "lol")  # a word that starts like it
