import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from read import plain, words_of
from strokes import read_strokes, to_points, to_strokes

XH = 0.123  # x-height of upstream's shared frame; baseline at y = 0, y grows downward
UP, DOWN, BIN, REL = -1.35, 0.4, 0.5, 12  # ascender and descender lines in x-heights; bin widths
FLOOR = 0.03


def flags(points, n=None, relative=False):
    # which bins along the word hold ink above the ascender line and below the descender line
    s = [q for q in to_strokes(points) if len(q)]
    if not s:
        return np.zeros((2, 0), bool), 0.0
    p = np.concatenate(s) / XH
    x, width = p[:, 0] - p[:, 0].min(), np.ptp(p[:, 0])
    n = (n or REL) if relative else int(np.ceil(max(width, 1e-6) / BIN))
    b = np.minimum((x / max(width, 1e-6) * n if relative else x / BIN).astype(int), n - 1)
    out = np.zeros((2, n), bool)
    np.logical_or.at(out[0], b, p[:, 1] < UP)
    np.logical_or.at(out[1], b, p[:, 1] > DOWN)
    return out, width


class Shapes:
    # a word's expected shape from its letters: each letter's width and how often it reaches above or below the
    # x-height band, fitted on real words; no neural network

    def __init__(self, rows):
        words = [(r["label"], to_points(r["strokes"])) for r in rows if r["label"] and len(r["strokes"])]
        self.chars = sorted({c for w, _ in words for c in w})
        ix = {c: i for i, c in enumerate(self.chars)}
        count, width = np.zeros((len(words), len(self.chars))), np.zeros(len(words))
        for k, (w, pts) in enumerate(words):
            for c in w:
                count[k, ix[c]] += 1
            width[k] = flags(pts)[1]
        self.width = np.clip(np.linalg.lstsq(count, width, rcond=None)[0], 0.2, 3.0)
        self.sigma = float(np.std(np.log(np.maximum(width, 0.1) / np.maximum(count @ self.width, 0.1))))
        hits, seen = np.ones((2, len(self.chars))), 2 * np.ones(len(self.chars))
        for w, pts in words:
            f, _ = flags(pts, 4 * len(w), relative=True)
            for j, c in enumerate(w):  # a letter's flags: its quarter-letter bins, centred on where it should be
                hits[:, ix[c]] += f[:, 4 * j:4 * j + 4].any(1)
                seen[ix[c]] += 1
        self.p = hits / seen
        self.ix = ix

    def of(self, words, bins=40):
        # expected flags of each word, on relative bins (the whole word) and on absolute bins (from its left edge)
        rel, ab, w = np.full((len(words), 2, REL), FLOOR), np.full((len(words), 2, bins), FLOOR), np.zeros(len(words))
        for k, word in enumerate(words):
            ids = [self.ix.get(c, self.ix.get(c.lower(), 0)) for c in word]
            edges = np.r_[0, np.cumsum(self.width[ids])]
            w[k] = edges[-1]
            for j, i in enumerate(ids):
                a, b = edges[j], edges[j + 1]
                r0, r1 = int(a / edges[-1] * REL), max(int(a / edges[-1] * REL) + 1, int(np.ceil(b / edges[-1] * REL)))
                rel[k, :, r0:r1] = np.maximum(rel[k, :, r0:r1], self.p[:, i, None])
                a0, a1 = int(a / BIN), max(int(a / BIN) + 1, int(np.ceil(b / BIN)))
                ab[k, :, a0:min(a1, bins)] = np.maximum(ab[k, :, a0:min(a1, bins)], self.p[:, i, None])
        return np.clip(rel, FLOOR, 1 - FLOOR), np.clip(ab, FLOOR, 1 - FLOOR), w


class Proposer:
    # a short list of words for a piece of ink, before any pen model looks at it: the dictionary ranked by how well
    # each word's expected shape fits the ink's, plus how common the word is

    def __init__(self, shapes, words, zipf, shape=1.0, prior=1.0):
        self.words, self.zipf, self.shape, self.prior = list(words), np.asarray(zipf, float), shape, prior
        self.shapes, (self.rel, self.ab, self.w) = shapes, shapes.of(self.words)
        self.index = {w: i for i, w in enumerate(self.words)}

    def scores(self, points, whole=True):
        if whole:
            f, width = flags(points, relative=True)
            fit = np.log(np.where(f[None], self.rel, 1 - self.rel)).sum((1, 2))
            size = -0.5 * (np.log(max(width, 0.1) / self.w) / self.shapes.sigma) ** 2
        else:  # only the part written so far: the word's first bins, and the word must be at least as wide
            f, width = flags(points)
            n = min(f.shape[1], self.ab.shape[2])
            fit = np.log(np.where(f[None, :, :n], self.ab[:, :, :n], 1 - self.ab[:, :, :n])).sum((1, 2))
            size = -0.5 * (np.maximum(0, np.log(max(width, 0.1) / self.w)) / self.shapes.sigma) ** 2
        return self.shape * (fit + size) + self.prior * np.log(10) * self.zipf

    def propose(self, points, k=64, whole=True):
        return [self.words[i] for i in np.argsort(-self.scores(points, whole))[:k]]


def dictionary(n):
    import wordfreq
    words = [w for w in wordfreq.top_n_list("en", n) if any(c.isalpha() for c in w)]
    return words, [wordfreq.zipf_frequency(w, "en") for w in words]


def main():
    p = argparse.ArgumentParser(description="propose words for held-out ink by shape and frequency, and measure how often the true "
                                            "word is in the first k; optionally let a pen model pick from them")
    p.add_argument("checkpoints", nargs="*", help="pen models to read with: they score each proposed word against the ink")
    p.add_argument("--train", default="data/iam_train.hand.parquet", help="fit the letters' shapes here")
    p.add_argument("--tune", default="data/iam_val.hand.parquet", help="choose the weights of shape and frequency here")
    p.add_argument("--test", default="data/iam_test.hand.parquet")
    p.add_argument("--words", type=int, default=500)
    p.add_argument("--vocab", type=int, default=50000, help="dictionary size, by frequency (wordfreq, English)")
    p.add_argument("--k", default="1,5,16,64,256")
    p.add_argument("--read_k", type=int, default=32, help="proposed words a pen model scores, each also capitalised")
    p.add_argument("--seen", default="0.3,0.5,0.7,1")
    p.add_argument("--transcriber", default="", help="a trained ink-to-letters reader (tools/transcribe.py): propose by its letters, "
                                                     "not by the word's shape")
    p.add_argument("--tune_words", type=int, default=300)
    p.add_argument("--device", default="cpu", help="where the transcriber runs")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="out/read/propose.md")
    args = p.parse_args()
    import pengpt as P
    from read import costs
    ks, seen = [int(k) for k in args.k.split(",")], [float(f) for f in args.seen.split(",")]
    t0 = time.perf_counter()
    words, zipf = dictionary(args.vocab)
    if args.transcriber:
        from transcribe import CTCProposer, load
        make = lambda: CTCProposer(load(args.transcriber, args.device), words, zipf, device=args.device)
        print(f"transcriber {args.transcriber}, {len(words)} words", flush=True)
    else:
        shapes = Shapes(read_strokes(args.train))
        make = lambda: Proposer(shapes, words, zipf)
        print(f"fitted {len(shapes.chars)} letters' shapes, {len(words)} words, {time.perf_counter() - t0:.0f}s", flush=True)
    _, _, _, ckpt = P.load_for_sampling("out/release/hand.pt", "cpu")
    st = P.stroke_tokenizer(P.restore(ckpt["data_config"]), ckpt["merges"])  # inks are cut on this tokenizer's tokens

    def inks(rows):
        out = []
        for r in rows:
            t = st.encode_word(to_points(r["strokes"]))
            out.append((r["label"], t, {f: st.decode(t[:max(1, round(f * len(t)))]) for f in seen}))
        return out

    def fit_of(prop, pts, whole):  # the proposer's own evidence for every dictionary word, without frequency
        keep, (prop.shape, prop.prior) = (prop.shape, prop.prior), (1.0, 0.0)
        fit = prop.scores(pts, whole)
        prop.shape, prop.prior = keep
        return fit

    def rank(s, label):
        i = prop.index.get(plain(label))
        return (s >= s[i]).sum() if i is not None else 10 ** 9  # ties count against the true word

    def proposed(items, f, weights):
        # each word's rank, and its first read_k proposals with their fit and frequency, for the pen models to judge
        ranks, lists, took = [], [], 0.0
        for lab, _, pts in items:
            t1 = time.perf_counter()
            fit = fit_of(prop, pts[f], f >= 1)
            s = weights[0] * fit + weights[1] * np.log(10) * prop.zipf
            took += time.perf_counter() - t1
            ranks.append(rank(s, lab))
            i = np.argsort(-s)[:args.read_k]
            lists.append(([prop.words[j] for j in i], fit[i], prop.zipf[i]))
        return np.array(ranks), lists, took / max(len(items), 1)

    def judged(model, dataset, items, rows, lists, f):
        # the pen model's cost of the ink under each proposed word (the better of lower case and capitalised)
        out, took = [], 0.0
        for (lab, _, _), r, (cands, fit, zipf) in zip(items, rows, lists):
            tok = dataset.stroke_tok.encode_word(to_points(r["strokes"]))  # each model reads ink in its own tokens
            texts = [v for w in cands for v in dict.fromkeys([w, w.capitalize()])]
            t1 = time.perf_counter()
            c = costs(model, dataset, tok, texts, max(1, round(f * len(tok))), end=f >= 1)
            took += time.perf_counter() - t1
            pen = np.array([min(c[k] for k, v in enumerate(texts) if v.lower() == w) for w in cands])
            out.append((plain(lab), [plain(w) for w in cands], pen, fit, zipf))
        return out, took / max(len(items), 1)

    def read_with(judgements, a, b):  # one score: the pen model's log-likelihood, plus the proposer's fit and frequency
        top1, top5 = [], []
        for lab, cands, pen, fit, zipf in judgements:
            order = list(dict.fromkeys(cands[k] for k in np.argsort(-(-pen + a * fit + b * np.log(10) * zipf))))
            top1.append(order[0] == lab)
            top5.append(lab in order[:5])
        return np.mean(top1), np.mean(top5)

    tune_rows = words_of(args.tune, args.tune_words, args.seed + 1)
    tune = inks(tune_rows)
    prop, best = make(), {}
    grid = [(a, b) for a in ((0.25, 0.5, 1, 2) if args.transcriber else (0, 0.1, 0.25, 0.5, 1)) for b in (0, 0.5, 1, 2) if a or b]
    for f in seen:  # one pair of weights for whole words, one for words in progress, chosen on other words
        fits = [fit_of(prop, pts[f], f >= 1) for _, _, pts in tune]
        recall = [np.mean([rank(a * fit + b * np.log(10) * prop.zipf, lab) <= 64 for fit, (lab, _, _) in zip(fits, tune)]) for a, b in grid]
        best[f] = grid[int(np.argmax(recall))]
        print(f"seen {f:.0%}: shape {best[f][0]}, frequency {best[f][1]}, recall@64 on {args.tune} {max(recall):.1%}", flush=True)
    rows = words_of(args.test, args.words, args.seed)
    test = inks(rows)
    oov = np.mean([plain(lab) not in set(words) for lab, _, _ in test])
    lines = ["| Ink seen | " + " | ".join(f"In first {k}" for k in ks) + " | ms to propose |", "|---" * (len(ks) + 2) + "|"]
    models = [(os.path.basename(os.path.dirname(os.path.abspath(c))), *P.load_for_sampling(c, "cpu")[:2]) for c in args.checkpoints]
    read = ["| Model | Ink seen | Pen model alone: first | in first 5 | All three: first | in first 5 | weights | ms to read |",
            "|---|---|---|---|---|---|---|---|"]
    joint = [(a, b) for a in (0, 0.25, 0.5, 1, 2) for b in (0, 0.5, 1, 2)]
    for f in seen:
        ranks, lists, took = proposed(test, f, best[f])
        lines.append(f"| {f:.0%} | " + " | ".join(f"{np.mean(ranks <= k):.1%}" for k in ks) + f" | {1000 * took:.0f} |")
        print(lines[-1], flush=True)
        if not models:
            continue
        _, tune_lists, _ = proposed(tune, f, best[f])
        for name, model, dataset in models:
            model.eval()
            on_tune, _ = judged(model, dataset, tune, tune_rows, tune_lists, f)
            a, b = joint[int(np.argmax([read_with(on_tune, a, b)[0] for a, b in joint]))]
            on_test, took = judged(model, dataset, test, rows, lists, f)
            alone, both = read_with(on_test, 0, 0), read_with(on_test, a, b)
            read.append(f"| {name} | {f:.0%} | {alone[0]:.1%} | {alone[1]:.1%} | {both[0]:.1%} | {both[1]:.1%} | {a}/{b} | {1000 * took:.0f} |")
            print(read[-1], flush=True)
    text = ("\n".join(lines) + f"\n\n{len(test)} words of {args.test}; {oov:.1%} are not among the {len(words)} dictionary words, so "
            f"no list can hold them. Weights chosen on {args.tune}: " + ", ".join(f"{f:.0%} {a}/{b}" for f, (a, b) in best.items()) +
            " (shape/frequency).\n")
    if models:
        text += ("\n" + "\n".join(read) + f"\n\nEach model scores the first {args.read_k} proposed words, each also capitalised, "
                 "against the ink (`tools/read.py`'s costs). *Alone* ranks them by that cost; *all three* adds the proposer's fit "
                 "and the word's log frequency, with weights (fit/frequency) chosen on the tuning words. A word counts as read "
                 "when it matches the label ignoring case and punctuation.\n")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        fh.write(text)
    print(text)


if __name__ == "__main__":
    main()
