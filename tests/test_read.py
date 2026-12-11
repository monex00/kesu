import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
from read import candidates, costs, plain
from pengpt import IGNORE_INDEX, DataConfig, Labels, ModelConfig, PenDataset, PenTransformer, ScribeTokenizer


def tiny():
    cfg = DataConfig(max_seq_length=128, max_text_length=20, grid=0.02, seed=0)
    st = ScribeTokenizer(grid=cfg.grid)
    dataset = PenDataset([], [], [], st, Labels(cfg), cfg, augment=False)
    torch.manual_seed(0)
    model = PenTransformer(ModelConfig(n_layer=2, n_head=2, n_embd=32, vocab_size=st.vocab_size, block_size=cfg.max_seq_length,
                                       context_vocab_size=dataset.told.tok.vocab_size, context_block_size=cfg.max_text_length + 1)).eval()
    t = np.linspace(0, 1, 40)
    tokens = st.encode_word(np.c_[0.3 * t, 0.05 * np.sin(12 * t), np.ones_like(t)])
    return model, dataset, tokens


def test_candidates_put_the_word_first_and_skip_its_spellings():
    vocab, rng = ["the", "The", "then", "than", "cat", "the.", "dog", "thee"], np.random.default_rng(0)
    for hard in (False, True):
        out = candidates("the", vocab, 4, rng, hard)
        assert out[0] == "the" and len(set(out)) == 4
        assert all(plain(w) != "the" for w in out[1:])
    assert set(candidates("the", vocab, 4, rng, hard=True)[1:]) == {"then", "than", "thee"}


def test_whole_word_cost_is_the_training_loss_of_its_item():
    model, dataset, tokens = tiny()
    c = costs(model, dataset, tokens, ["cab", "dad"])
    x, told, y, w = dataset.make_item(tokens, dataset.encode_text("cab"))
    logits, _ = model(x[None], told[None], source=w[None])
    want = F.cross_entropy(logits.transpose(1, 2), y[None], ignore_index=IGNORE_INDEX, reduction="sum").item()
    assert np.isclose(c[0], want, rtol=1e-5) and c.shape == (2,) and np.isfinite(c).all()


def test_part_of_a_word_scores_only_the_ink_seen_and_no_end():
    model, dataset, tokens = tiny()
    k = len(tokens) // 2
    part, whole = costs(model, dataset, tokens, ["cab"], keep=k, end=False), costs(model, dataset, tokens[:k], ["cab"])
    assert part[0] < whole[0]  # the same ink without the end of the word
    assert np.allclose(costs(model, dataset, tokens, ["egg", "egg"], keep=k, end=False), costs(model, dataset, tokens, ["egg"], keep=k, end=False)[0])
