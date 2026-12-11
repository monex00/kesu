import argparse
import os
import sys
import time
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pengpt as P
from legible import distance
from strokes import read_strokes, to_points


def plain(t):
    return "".join(c for c in t.lower() if c.isalnum())


def candidates(word, vocab, n, rng, hard=False):
    # the true word first, then n - 1 others that differ from it once case and punctuation are dropped
    others = [v for v in vocab if plain(v) != plain(word)]
    if hard:  # the closest spellings, ties broken at random
        near = np.array([distance(plain(word), plain(v)) for v in others]) + rng.random(len(others))
        return [word] + [others[i] for i in np.argsort(near)[:n - 1]]
    return [word] + [others[i] for i in rng.choice(len(others), n - 1, replace=False)]


@torch.inference_mode()
def costs(model, dataset, tokens, texts, keep=None, end=True):
    # nats of the first `keep` ink tokens under each text, plus the end of the word if it is whole: analysis by
    # synthesis, the text that explains the ink best is the reading
    st, t = dataset.stroke_tok, np.asarray(tokens[:keep], np.int64)
    seq = np.r_[st.BOS, t, st.END] if end else np.r_[st.BOS, t]
    x, y = torch.from_numpy(seq[:-1])[None], torch.from_numpy(seq[1:])[None]
    device, n = next(model.parameters()).device, len(texts)
    told = torch.from_numpy(np.stack([dataset.encode_text(w) for w in texts])).to(device)
    logits, _ = model(x.to(device).expand(n, -1), told, source=torch.zeros(n, dtype=torch.long, device=device))
    return F.cross_entropy(logits.transpose(1, 2), y.to(device).expand(n, -1), reduction="none").sum(1).cpu().numpy()


def words_of(path, n, seed):
    rows = [r for r in read_strokes(path) if len(plain(r["label"])) >= 2 and any(c.isalpha() for c in r["label"])]
    return [rows[i] for i in np.random.default_rng(seed).permutation(len(rows))[:n]]


def main():
    p = argparse.ArgumentParser(description="can a handwriting model read: each held-out word's ink, whole or cut short, scored "
                                            "under the true word and n - 1 others; the reading is the word that explains the ink best")
    p.add_argument("checkpoints", nargs="+")
    p.add_argument("--test", default="data/iam_test.hand.parquet")
    p.add_argument("--vocab", default="data/iam_train.hand.parquet", help="the words to draw others from, and their frequencies")
    p.add_argument("--words", type=int, default=500)
    p.add_argument("--n", default="16,64", help="list sizes, true word included")
    p.add_argument("--seen", default="0.3,0.5,0.7,1", help="fractions of the ink seen; 1 is the whole word, its end included")
    p.add_argument("--threads", type=int, default=0, help="torch CPU threads (0: torch's default)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="out/read/read.md")
    args = p.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    sizes, seen = [int(k) for k in args.n.split(",")], [float(f) for f in args.seen.split(",")]
    counts = Counter(r["label"] for r in read_strokes(args.vocab, strokes=False))
    vocab = sorted(w for w in counts if any(c.isalpha() for c in w))
    prior = lambda w: np.log(counts.get(w, 0) + 1) - np.log(sum(counts.values()) + len(counts))
    test = words_of(args.test, args.words, args.seed)
    lines = ["| Model | Others | Ink seen | Read first | In first 5 | First, with word frequencies | ms a word |", "|---|---|---|---|---|---|---|"]
    for path in args.checkpoints:
        model, dataset, _, _ = P.load_for_sampling(path, "cpu")
        model.eval()
        name, rng = os.path.basename(os.path.dirname(os.path.abspath(path))) or path, np.random.default_rng(args.seed)
        lists = {(n, hard): [candidates(r["label"], vocab, n, rng, hard) for r in test] for n in sizes for hard in (False, True)}
        tokens = [dataset.stroke_tok.encode_word(to_points(r["strokes"])) for r in test]
        for (n, hard), texts in lists.items():
            logp = np.array([[prior(w) for w in t] for t in texts])
            for f in seen:
                ranks, ranked, took = [], [], 0.0
                for k, (tok, cands) in enumerate(zip(tokens, texts)):
                    t0 = time.perf_counter()
                    c = costs(model, dataset, tok, cands, max(1, round(f * len(tok))), end=f >= 1)
                    took += time.perf_counter() - t0
                    ranks.append(1 + (c[1:] < c[0]).sum())
                    ranked.append(1 + ((c - logp[k])[1:] < (c - logp[k])[0]).sum())
                ranks, ranked = np.array(ranks), np.array(ranked)
                lines.append(f"| {name} | {n - 1} {'close' if hard else 'random'} | {f:.0%} | {np.mean(ranks == 1):.1%} | "
                             f"{np.mean(ranks <= 5):.1%} | {np.mean(ranked == 1):.1%} | {1000 * took / len(tokens):.0f} |")
                print(lines[-1], flush=True)
    text = "\n".join(lines) + (f"\n\n{len(test)} words of {args.test} (two or more letters), each scored under itself and n - 1 others "
                               f"from {args.vocab}: random ones, or the closest spellings. Read first: the true word has the "
                               f"lowest nats. Word frequencies: log count in {args.vocab}, plus one. CPU, "
                               f"{torch.get_num_threads()} threads, one batch of n texts a word.\n")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
