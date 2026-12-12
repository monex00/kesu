"""Erase part of a drawing and draw it again, or add to a drawing what a caption asks for.

A drawing is one token sequence whose pen position adds up along it, so the strokes to draw go after the strokes that
stay, in one sequence, behind a mark: the WORD token, which drawings never use. The model learns to draw what is
missing after the mark. Training mixes three kinds of item:

- a part erased: the strokes whose centres fall in a random square, or the last few strokes, move behind the mark;
- a thing added: a second drawing of another kind, shrunk and set on the first, goes behind the mark, and the model
  is told "<first> with <second>";
- a whole drawing, as before, so the model still draws from nothing.

    python inpaint.py vectors --dataset data/quickdraw.sketch.parquet          # the vectors the drawings are told
    python inpaint.py train --init out/release/sketch.pt --dataset data/quickdraw.sketch.parquet --out_dir out/inpaint
"""
import argparse
import os
import sys
from dataclasses import fields, replace

import numpy as np
import torch

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "inference")]
import pengpt as P
from strokes import to_points, to_strokes


def cut(points, rng, tail=0.3, least=0.12, most=0.35):
    # the strokes that stay and the strokes to draw again: those whose centres fall in a square around one stroke's
    # centre, or (tail of the time) the last few strokes; None when there is nothing to split
    strokes = to_strokes(points)
    n = len(strokes)
    if n < 2:
        return None
    c = np.array([s.mean(0) for s in strokes])
    gone = np.zeros(n, bool)
    if rng.random() >= tail:
        p = np.concatenate(strokes)
        half = rng.uniform(least, most) * max(np.ptp(p, 0).max(), 1e-6)
        gone = (np.abs(c - c[rng.integers(n)]) <= half).all(1)
    if gone.all() or not gone.any():
        gone = np.arange(n) >= n - rng.integers(1, max(1, n // 2) + 1)
    return [s for s, g in zip(strokes, gone) if not g], [s for s, g in zip(strokes, gone) if g]


def marked(st, kept, new):
    # one sequence: the strokes kept, the mark, the strokes to draw; merges never cross the mark
    base = st.encode_bases([to_points(kept + new)])[0]
    split = len(st.encode_bases([to_points(kept)])[0]) if kept else 0
    return st.apply_merges(np.r_[base[:split], st.WORD, base[split:]].astype(np.int64))


def set_on(first, second, rng, least=0.25, most=0.5):
    # the second drawing shrunk and put somewhere on the first's box (a little past its edges)
    a, b = np.concatenate(first), np.concatenate(second)
    lo, hi = a.min(0), a.max(0)
    k = rng.uniform(least, most) * max(np.ptp(a, 0).max(), 1e-6) / max(np.ptp(b, 0).max(), 1e-6)
    at = lo + rng.uniform(-0.1, 1.1, 2) * (hi - lo)
    mid = (b.min(0) + b.max(0)) / 2
    return [(s - mid) * k + at for s in second]


class InpaintDataset(P.PenDataset):
    plain, add = 0.15, 0.25

    def batch(self, indices):
        items = [self.item(np.random.default_rng([self.seed, int(i)])) for i in indices]
        return tuple(torch.stack(t) for t in zip(*items))

    def item(self, rng):
        chosen, words, rng = self.draw(rng)
        chosen, points, st, block = chosen[:1], words[0], self.stroke_tok, self.cfg.max_seq_length
        roll = rng.random()
        if roll < self.add:
            i = int(chosen[0])
            other = self.indices[rng.integers(len(self.indices))]
            if self.bank_texts[other] != self.bank_texts[i]:
                first = to_strokes(points)
                second = set_on(first, to_strokes(self.bank_points[other]), rng)
                tokens = marked(st, first, second)
                if len(tokens) <= block - 2:
                    told = f"{self.bank_texts[i]} with {self.bank_texts[other]}"
                    return self.make_item(tokens, self.encode_text(told), int(self.source_ids[i]))
        split = None if roll >= 1 - self.plain else cut(points, rng)
        tokens = marked(st, *split) if split else st.apply_merges(st.encode_bases([points])[0])
        if len(tokens) > block - 2:
            tokens = st.apply_merges(st.encode_bases([points])[0])
        return self.make_item(*self.join(chosen, [tokens], [points], rng))


def inpainting(dataset):
    dataset.__class__ = InpaintDataset
    for part in (*getattr(dataset, "parts", {}).values(), *getattr(dataset, "seen", {}).values()):
        part.__class__ = InpaintDataset
    return dataset


@torch.no_grad()
def redraw(model, dataset, kept, text, temperature=0.6, guidance=2.0, seed=0, source="", mark=True):
    # the strokes the model draws behind the mark, after the strokes kept (in the frame of the whole drawing);
    # without the mark it only continues the drawing, which is all the released model can do
    st, device = dataset.stroke_tok, next(model.parameters()).device
    pre = marked(st, list(kept), []) if kept else np.zeros(0, np.int64)
    pre = pre if mark else pre[pre != st.WORD]
    seq = torch.tensor([[st.BOS, *pre]], device=device)
    out = model.generate(seq, torch.from_numpy(dataset.encode_text(text))[None].to(device), dataset.cfg.max_seq_length - 1 - seq.shape[1],
                         temperature=temperature, end_token=st.END, pad_token=st.PAD,
                         source=torch.tensor([P.source_id(dataset, source)], device=device), guidance=guidance,
                         blank=torch.from_numpy(dataset.encode_text(""))[None].to(device),
                         generator=torch.Generator(device).manual_seed(seed))
    new = st.before_end(out[0, seq.shape[1]:].cpu().numpy())
    tokens = np.r_[pre, new]
    return to_strokes(st.decode_word(tokens[tokens < st.PAD]))[len(kept):]


def text_tower(path):
    # the release's 8-bit SigLIP 2 text tower (inference/words.py) in place of the full model, for captions
    import vectors
    from words import Words
    enc = Words(path)

    class Tower:
        def texts(self, texts):
            return np.stack([enc(t) for t in texts])
    vectors.encoder = lambda name="siglip": Tower()
    P.Vectors.encoder = Tower()


def finetune(init, data_overrides, train_cfg):
    # train from a released checkpoint on other data: its model, merges, sources and data config, the files and
    # options given; the datasets learn to inpaint
    ckpt = P.read_checkpoint(init)
    data_cfg = replace(P.restore(ckpt["data_config"]), **data_overrides)
    model_cfg = ckpt["model_config"]
    make, build = P.create_datasets, P.build

    def datasets(cfg, merges=None, sources=None):
        train, test, st = make(cfg, merges or ckpt["merges"], sources or ckpt["sources"])
        return inpainting(train), inpainting(test), st

    def started(cfg):
        model = build(cfg)
        model.load_state_dict(ckpt["model"])
        return model
    P.create_datasets, P.build = datasets, (lambda cfg: started(cfg) if not train_cfg.resume else build(cfg))
    try:
        P.need_vectors(data_cfg) if data_cfg.vectors else None
        P.train(data_cfg, model_cfg, train_cfg)
    finally:
        P.create_datasets, P.build = make, build


def write_vectors(path, label, image):
    # the vector table beside a drawing file, laid out as vectors.py reads it: int8 rows, one column each
    import json
    import pyarrow as pa
    import pyarrow.parquet as pq
    from strokes import StrokeFile
    from vectors import order, said, table_path
    f, cols = StrokeFile(path), {}
    for name, v in (("image", image), ("label", label)):
        a = np.rint(v / np.maximum(np.abs(v).max(-1, keepdims=True), 1e-12) * 127).astype(np.int8)
        cols[name] = pa.FixedSizeListArray.from_arrays(pa.array(a.ravel()), a.shape[1])
    table = pa.table({"id": pa.array([f.tables["id"][j] for j in f.cols["id"]]), **cols})
    meta = {"encoder": "siglip", "order": str(order(f)), "said": json.dumps({"image": said(f, "image"), "label": said(f, "label")})}
    pq.write_table(table.replace_schema_metadata(meta), table_path(path), row_group_size=1024)


def vectors_command(args):
    # label: each drawing's caption through the text tower; image: the drawing seen by the full SigLIP 2 image tower,
    # or with --text_only the caption again (for a quick run without the image tower)
    from strokes import StrokeFile
    f = StrokeFile(args.dataset)
    labels = [f.tables["label"][j] for j in f.cols["label"]]
    if args.text_tower:
        text_tower(args.text_tower)
    import vectors
    enc = vectors.encoder()
    kinds = sorted(set(labels))
    told = dict(zip(kinds, enc.texts(kinds).astype(np.float32)))
    label = np.stack([told[t] for t in labels])
    if args.text_only:
        image = label
    else:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))
        from guidance import picture
        full = vectors.Siglip()
        image = np.concatenate([full.images(np.stack([picture(f.strokes(j)) for j in range(k, min(k + 512, len(f)))])).astype(np.float32)
                                for k in range(0, len(f), 512)])
    write_vectors(args.dataset, label, image)
    print(f"wrote {'caption' if args.text_only else 'picture'} and caption vectors of {len(f):,} drawings beside {args.dataset}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    v = sub.add_parser("vectors", help="the vectors table a drawing file needs to train the drawing model")
    v.add_argument("--dataset", required=True)
    v.add_argument("--text_tower", default="out/release/siglip-text.npz", help="captions through this 8-bit tower; empty for the full model")
    v.add_argument("--text_only", action="store_true")
    t = sub.add_parser("train", help="fine-tune a released drawing model to inpaint")
    t.add_argument("--init", default="out/release/sketch.pt")
    t.add_argument("--dataset", required=True)
    t.add_argument("--holdout", type=int, default=50)
    t.add_argument("--max_train", type=int, default=0)
    t.add_argument("--text_tower", default="out/release/siglip-text.npz")
    for f in fields(P.TrainConfig):
        if f.name not in ("resume",):
            kind = type(f.default)
            t.add_argument(f"--{f.name}", type=(lambda s: s.lower() in ("1", "true", "yes")) if kind is bool else kind, default=f.default)
    t.add_argument("--resume", default="")
    args = p.parse_args(argv)
    if args.command == "vectors":
        return vectors_command(args)
    if args.text_tower:
        text_tower(args.text_tower)
    train_cfg = P.TrainConfig(**{f.name: getattr(args, f.name) for f in fields(P.TrainConfig)})
    finetune(args.init, {"dataset": args.dataset, "vocab": args.dataset, "tokens": "", "holdout": args.holdout, "max_train": args.max_train},
             train_cfg)


if __name__ == "__main__":
    main()
