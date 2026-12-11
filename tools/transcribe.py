import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, ".")
from strokes import read_strokes, to_points

XH = 0.123  # upstream's shared frame: x-height 0.123, baseline at y = 0, points about 0.01 apart


def features(points):
    # one row a point: the step from the last point and the height above the baseline, both in x-heights, and
    # whether the pen lifts after it
    p = np.asarray(points, np.float32).reshape(-1, 3)
    down = p[p[:, 2] == 1]
    if not len(down):
        return np.zeros((0, 4), np.float32)
    lifts = np.flatnonzero(p[:, 2] == 0) - np.arange(1, (p[:, 2] == 0).sum() + 1)  # index, among pen-down points, before each lift
    xy = down[:, :2] / XH
    step = np.diff(np.r_[xy[:1], xy], axis=0)
    up = np.zeros(len(xy), np.float32)
    up[np.clip(lifts, 0, len(xy) - 1)] = 1
    return np.c_[step, xy[:, 1:], up].astype(np.float32)


def bend(points, rng):
    # a little scale, slant, rotation and wobble, so the reader does not learn the exact hands of the training set
    p = np.asarray(points, np.float32).copy()
    s, shear, turn = rng.uniform(0.85, 1.15), rng.uniform(-0.3, 0.3), rng.uniform(-0.05, 0.05)
    m = np.array([[math.cos(turn), -math.sin(turn)], [math.sin(turn), math.cos(turn)]]) @ np.array([[1, shear], [0, 1]]) * s
    p[:, :2] = p[:, :2] @ m.T.astype(np.float32) * np.array([rng.uniform(0.9, 1.1), 1], np.float32)
    p[:, :2] += rng.normal(0, 0.0015, (len(p), 2)).astype(np.float32) * (p[:, 2:] == 1)
    return p


class Transcriber(nn.Module):
    # ink to letters with CTC: two convolutions (the second halves the length) and a two-layer bidirectional LSTM

    def __init__(self, alphabet, width=128, layers=2):
        super().__init__()
        self.alphabet = alphabet
        self.conv = nn.Sequential(nn.Conv1d(4, width, 5, padding=2), nn.GELU(), nn.Conv1d(width, width, 5, stride=2, padding=2), nn.GELU())
        self.rnn = nn.LSTM(width, width, layers, batch_first=True, bidirectional=True, dropout=0.2 if layers > 1 else 0.0)
        self.out = nn.Linear(2 * width, len(alphabet) + 1)  # 0 is the blank

    def forward(self, x, lengths):
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        lengths = (lengths + 1) // 2
        h = nn.utils.rnn.pack_padded_sequence(h, lengths.cpu(), batch_first=True, enforce_sorted=False)
        h, _ = self.rnn(h)
        h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True)
        return self.out(h).log_softmax(-1), lengths

    def encode(self, text):
        ix = {c: i + 1 for i, c in enumerate(self.alphabet)}
        return [ix[c] for c in text if c in ix]

    def greedy(self, logp):
        best, out, last = logp.argmax(-1).tolist(), [], 0
        for k in best:
            if k and k != last:
                out.append(self.alphabet[k - 1])
            last = k
        return "".join(out)

    @torch.inference_mode()
    def log_probs(self, points):
        x = torch.from_numpy(features(points))[None].to(next(self.parameters()).device)
        logp, n = self(x, torch.tensor([len(x[0])]))
        return logp[0, :n[0]]


class Spellings:
    # many words in a prefix tree, so words that begin alike share their CTC states: a node is a letter after its
    # parent's, with two states, the letter and the blank after it; the root holds the leading blank

    def __init__(self, labels, device="cpu"):
        kids, par, let, self.end = [{}], [0], [0], []
        for l in labels:
            n = 0
            for c in l:
                if c not in kids[n]:
                    kids[n][c] = len(par)
                    kids.append({}), par.append(n), let.append(c)
                n = kids[n][c]
            self.end.append(n)
        depth = np.zeros(len(par), int)
        for n in range(1, len(par)):  # a parent always comes before its children
            depth[n] = depth[par[n]] + 1
        par, let = torch.tensor(par), torch.tensor(let)
        self.same = (let == let[par]) | (par == 0)  # no skip from the parent's letter when it is the same letter, or the root
        self.first = (par == 0) & (torch.arange(len(par)) > 0)
        self.levels = [torch.from_numpy(np.flatnonzero(depth == d)).to(device) for d in range(1, depth.max() + 1)]
        self.par, self.let, self.same, self.first, self.end = (t.to(device) for t in (par, let, self.same, self.first, torch.tensor(self.end)))

    @torch.inference_mode()
    def scores(self, logp):
        # CTC forward pass of one ink against every word at once: the log-likelihood that the ink spells the whole
        # word, and that it spells some beginning of it (the best one), the score of a word still being written
        logp, neg = logp.to(self.par.device), torch.tensor(-1e30, device=self.par.device)
        L = torch.where(self.first, logp[0][self.let], neg)
        B = torch.full_like(L, -1e30)
        B[0] = logp[0, 0]
        for t in range(1, len(logp)):
            into = torch.logaddexp(torch.logaddexp(L, B[self.par]), torch.where(self.same, neg, L[self.par]))
            L, B = into + logp[t][self.let], torch.logaddexp(B, L) + logp[t, 0]
            L[0] = neg
        best = torch.maximum(L, B)
        best[0] = neg
        for ix in self.levels:  # the best beginning on the way down to each node
            best[ix] = torch.maximum(best[ix], best[self.par[ix]])
        return torch.logaddexp(L, B)[self.end].cpu().numpy(), best[self.end].cpu().numpy()


def prefix_scores(logp, labels):
    return Spellings(labels).scores(logp)


class CTCProposer:
    # the dictionary ranked by how well the transcriber's letters fit each word (the whole word, or its best
    # beginning while the word is being written), plus how common the word is; a word may also be capitalised

    def __init__(self, model, words, zipf, shape=1.0, prior=1.0, device="cpu"):
        self.model, self.words, self.zipf, self.shape, self.prior = model.eval(), list(words), np.asarray(zipf, float), shape, prior
        self.index = {w: i for i, w in enumerate(self.words)}
        spelt = [model.encode(w) for w in self.words] + [model.encode(w.capitalize()) for w in self.words]
        ok = [0 < len(l) == len(w) for l, w in zip(spelt, self.words + [w.capitalize() for w in self.words])]
        self.unknown = ~np.array(ok)  # a letter the transcriber never saw: dropping it would make it another word
        self.spell = Spellings([l if k else [1] for l, k in zip(spelt, ok)], device)
        self.cache = {}

    def fit(self, points, whole=True):
        key = (id(points), whole)
        if key not in self.cache:
            self.cache = {k: v for k, v in self.cache.items() if k[0] == key[0]}  # only the ink being read now
            logp = self.model.log_probs(points)
            if len(logp):
                both = np.where(self.unknown, -1e30, self.spell.scores(logp)[0 if whole else 1])
                self.cache[key] = np.maximum(both[:len(self.words)], both[len(self.words):]).astype(np.float32)
            else:
                self.cache[key] = np.zeros(len(self.words), np.float32)
        return self.cache[key]

    def scores(self, points, whole=True):
        return self.shape * self.fit(points, whole) + self.prior * np.log(10) * self.zipf

    def propose(self, points, k=64, whole=True):
        return [self.words[i] for i in np.argsort(-self.scores(points, whole))[:k]]


def load(path, device="cpu"):
    saved = torch.load(path, map_location=device, weights_only=False)
    model = Transcriber(saved["alphabet"], **saved["shape"])
    model.load_state_dict(saved["model"])
    return model.to(device).eval()


def batches(rows, model, size, rng, augment):
    order = rng.permutation(len(rows)) if augment else np.arange(len(rows))
    for k in range(0, len(order), size):
        chosen = [rows[i] for i in order[k:k + size]]
        xs = [torch.from_numpy(features(bend(p, rng) if augment else p)) for p, _ in chosen]
        ys = [torch.tensor(model.encode(t), dtype=torch.long) for _, t in chosen]
        keep = [i for i, (x, y) in enumerate(zip(xs, ys)) if len(y) and (len(x) + 1) // 2 >= 2 * len(y) + 1]
        if not keep:
            continue
        xs, ys = [xs[i] for i in keep], [ys[i] for i in keep]
        yield (nn.utils.rnn.pad_sequence(xs, batch_first=True), torch.tensor([len(x) for x in xs]),
               torch.cat(ys), torch.tensor([len(y) for y in ys]), [chosen[i][1] for i in keep])


def evaluate(model, rows, device, rng):
    from read import plain
    model.eval()
    right = total = 0
    with torch.inference_mode():
        for x, xl, _, _, texts in batches(rows, model, 128, rng, False):
            logp, n = model(x.to(device), xl.to(device))
            for k, t in enumerate(texts):
                right += plain(model.greedy(logp[k, :n[k]])) == plain(t)
                total += 1
    model.train()
    return right / max(total, 1)


def main():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    p = argparse.ArgumentParser(description="train a small ink-to-letters reader (CTC) on handwriting words: it proposes words, "
                                            "a pen model chooses among them")
    p.add_argument("--train", default="data/iam_train.hand.parquet")
    p.add_argument("--val", default="data/iam_val.hand.parquet")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--max_train", type=int, default=0, help="use only this many training words (0: all)")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="out/transcriber")
    args = p.parse_args()
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    load_rows = lambda path: [(to_points(r["strokes"]), r["label"]) for r in read_strokes(path) if r["label"] and len(r["strokes"])]
    train, val = load_rows(args.train), load_rows(args.val)
    train = train[:args.max_train or None]
    alphabet = "".join(sorted({c for _, t in train for c in t}))
    model = Transcriber(alphabet, args.width, args.layers).to(device)
    print(f"{len(train)} training words, {len(val)} validation words, {len(alphabet)} letters, "
          f"{sum(q.numel() for q in model.parameters()):,} parameters, {device}", flush=True)
    steps = args.epochs * math.ceil(len(train) / args.batch)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=0.05)
    os.makedirs(args.out, exist_ok=True)
    best, t0, log = -1.0, time.time(), open(os.path.join(args.out, "metrics.jsonl"), "a")
    for epoch in range(args.epochs):
        total = n = 0
        for x, xl, y, yl, _ in batches(train, model, args.batch, rng, True):
            logp, ol = model(x.to(device), xl.to(device))
            loss = F.ctc_loss(logp.transpose(0, 1), y.to(device), ol, yl.to(device), zero_infinity=True)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if sched.last_epoch < steps - 1:
                sched.step()
            total, n = total + loss.item(), n + 1
        acc = evaluate(model, val, device, rng)
        row = {"epoch": epoch + 1, "minutes": (time.time() - t0) / 60, "train_loss": total / max(n, 1), "val_words_read": acc}
        print(json.dumps(row), flush=True)
        log.write(json.dumps(row) + "\n")
        log.flush()
        saved = {"model": model.state_dict(), "alphabet": alphabet, "shape": {"width": args.width, "layers": args.layers}, **row}
        torch.save(saved, os.path.join(args.out, "last.pt"))
        if acc > best:
            best = acc
            torch.save(saved, os.path.join(args.out, "best.pt"))
    print(f"best validation words read exactly (greedy, no dictionary): {best:.1%}")


if __name__ == "__main__":
    main()
