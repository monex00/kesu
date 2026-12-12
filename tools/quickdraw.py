"""Quick, Draw! drawings (Google, CC BY 4.0) as a .sketch.parquet: the first drawings of each category that the game
itself recognized, read from the start of the public simplified files and scaled so the longer side is 1.

    python tools/quickdraw.py --per 2000 --out data/quickdraw.sketch.parquet
"""
import argparse
import json
import os
import sys
import urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from strokes import save_strokes

BUCKET = "https://storage.googleapis.com/quickdraw_dataset/full/simplified/"
CATEGORIES = "https://raw.githubusercontent.com/googlecreativelab/quickdraw-dataset/master/categories.txt"
ABOUT = {"source": "Quick, Draw! (Google), simplified, recognized only", "license": "CC BY 4.0"}


def drawing(line, least=2):
    # one simplified line -> its strokes, y down, the longer side 1; None if not recognized or too small to scale
    row = json.loads(line)
    strokes = [np.c_[x, y].astype(np.float64) for x, y in row["drawing"] if len(x)]
    if not row.get("recognized") or not strokes:
        return None
    p = np.concatenate(strokes)
    side = np.ptp(p, 0).max()
    if side < least:
        return None
    lo = p.min(0)
    return {"id": f"quickdraw/{row['key_id']}", "label": row["word"], "strokes": [(s - lo) / side for s in strokes]}


def first(lines, per):
    out = []
    for line in lines:
        d = drawing(line)
        if d:
            out.append(d)
            if len(out) == per:
                break
    return out


def category(word, per, cache=None):
    # reads the category's file only as far as it needs: per recognized drawings are near its start
    path = cache and os.path.join(cache, word + ".ndjson")
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            got = first(f, per)
        if len(got) == per:
            return got
    with urllib.request.urlopen(BUCKET + urllib.request.quote(word) + ".ndjson") as r:
        kept, got = [], []
        for raw in r:
            kept.append(raw.decode("utf-8"))
            got += first([kept[-1]], 1)
            if len(got) == per:
                break
    if path:
        os.makedirs(cache, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(kept)
    return got


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--categories", default="", help="comma-separated; all 345 when empty")
    p.add_argument("--per", type=int, default=2000, help="recognized drawings a category")
    p.add_argument("--cache", default="data/quickdraw_raw", help="where the read beginnings of the files are kept")
    p.add_argument("--out", default="data/quickdraw.sketch.parquet")
    args = p.parse_args(argv)
    words = [w for w in args.categories.split(",") if w] or urllib.request.urlopen(CATEGORIES).read().decode().split("\n")
    words = [w.strip() for w in words if w.strip()]
    rows = []
    for k, w in enumerate(words):
        rows += category(w, args.per, args.cache)
        print(f"{k + 1}/{len(words)} {w}: {len(rows):,} drawings", flush=True)
    save_strokes(rows, args.out, about=ABOUT)
    print(f"wrote {len(rows):,} drawings of {len(words)} categories to {args.out}")


if __name__ == "__main__":
    main()
