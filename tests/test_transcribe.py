import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
from transcribe import CTCProposer, Transcriber, features, prefix_scores


def test_features_mark_the_lifts_and_measure_in_x_heights():
    pts = np.array([[0, 0, 1], [0.123, 0, 1], [0.123, 0, 0], [0.246, -0.123, 1], [0.246, -0.123, 0]], np.float32)
    f = features(pts)
    assert f.shape == (3, 4)
    assert np.allclose(f[:, 0], [0, 1, 1]) and np.allclose(f[:, 2], [0, 0, -1])
    assert np.allclose(f[:, 3], [0, 1, 1])  # the pen lifts after the second point and after the last


def test_whole_word_scores_are_ctc_and_beginnings_score_words_in_progress():
    torch.manual_seed(0)
    logp = torch.randn(12, 5).log_softmax(-1)
    labels = [[1, 2], [1, 1, 3], [4]]
    whole, part = prefix_scores(logp, labels)
    for l, w in zip(labels, whole):
        want = -F.ctc_loss(logp[:, None], torch.tensor([l]), torch.tensor([12]), torch.tensor([len(l)]), reduction="sum")
        assert np.isclose(w, want.item(), atol=1e-4)
    spelt = torch.full((6, 4), -9.0)  # ink that clearly spells 1 then 2
    for t, k in enumerate([1, 1, 0, 2, 2, 0]):
        spelt[t, k] = 0.0
    spelt = spelt.log_softmax(-1)
    whole, part = prefix_scores(spelt, [[1, 2], [1, 2, 3], [3, 1]])
    assert whole[0] > whole[1] + 5 and part[1] > whole[1] + 5  # "12" is all there; "123" is begun, not finished
    assert part[1] > part[2] + 5


def test_the_prefix_tree_scores_words_that_share_beginnings_like_one_word_at_a_time():
    def alone(logp, l):  # plain CTC forward over one word's states; the best state but the leading blank is its best beginning
        ext = [0] + [x for c in l for x in (c, 0)]
        a = np.full(len(ext), -np.inf)
        a[0], a[1] = logp[0, 0], logp[0, ext[1]]
        for t in range(1, len(logp)):
            b = a.copy()
            for s in range(1, len(ext)):
                b[s] = np.logaddexp(a[s], a[s - 1])
                if s > 1 and ext[s] and ext[s] != ext[s - 2]:
                    b[s] = np.logaddexp(b[s], a[s - 2])
            a = b + logp[t, ext]
        return np.logaddexp(a[-1], a[-2]), a[1:].max()
    torch.manual_seed(1)
    logp = torch.randn(15, 4).log_softmax(-1)
    labels = [[1], [1, 1], [1, 1, 2], [1, 2], [1, 2, 2, 3], [2, 1], [3, 3, 3]]
    whole, part = prefix_scores(logp, labels)
    want = np.array([alone(logp.double().numpy(), l) for l in labels])
    assert np.allclose(whole, want[:, 0], atol=1e-4) and np.allclose(part, want[:, 1], atol=1e-4)


def test_a_small_transcriber_learns_two_words_and_proposes_them():
    torch.manual_seed(0)
    t = np.linspace(0, 1, 60, dtype=np.float32)
    inks = {"lo": np.c_[0.3 * t, -0.2 * np.abs(np.sin(6 * t)), np.ones_like(t)],
            "og": np.c_[0.3 * t, 0.15 * np.sin(9 * t), np.ones_like(t)]}
    model = Transcriber("glo", width=32, layers=1)
    opt = torch.optim.Adam(model.parameters(), 1e-2)
    x = torch.nn.utils.rnn.pad_sequence([torch.from_numpy(features(p)) for p in inks.values()], batch_first=True)
    y = torch.tensor(model.encode("lo") + model.encode("og"))
    for _ in range(150):
        logp, n = model(x, torch.tensor([60, 60]))
        loss = F.ctc_loss(logp.transpose(0, 1), y, n, torch.tensor([2, 2]))
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    assert [model.greedy(model.log_probs(p)) for p in inks.values()] == ["lo", "og"]
    prop = CTCProposer(model, ["go", "lo", "og", "log"], np.zeros(4))
    assert prop.propose(inks["og"], k=1)[0] == "og" and prop.propose(inks["lo"], k=1)[0] == "lo"
