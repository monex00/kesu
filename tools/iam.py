import argparse
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "inference")
from strokes import save_strokes
from tracing import author_id, standardize

SPLITS = ("train", "val", "test")


def word_id(stem, key, i, label):
    return f"{stem}-{key}-w{i}-" + "".join("_" if c in "/\\: " else c for c in label)


def pen_strokes(points):
    strokes, now = [], []
    for p in points:
        if p["ev"] == 0 and now:
            strokes.append(now)
            now = []
        now.append((float(p["x"]), float(p["y"])))
        if p["ev"] == 2:
            strokes, now = strokes + [now], []
    return [np.array(s) for s in strokes + [now] if s]


def words(path):
    stem, out = os.path.basename(path)[:-len(".json")], []
    for key, s in json.load(open(path, encoding="utf-8")).items():
        if not isinstance(s, dict) or not s.get("word_stroke") or not s.get("wholeword_segments") or not s.get("is_word_segmentation_valid", True):
            continue
        for i, w in enumerate(s["wholeword_segments"]):
            label, ranges = w.get("ocr_label", f"word_{i}"), w.get("ranges")
            if not label.strip() or not ranges:
                continue
            at = set(j for r in ranges for j in r)  # ScribeTokens keeps a word's points in recorded order, whatever order its ranges list them in
            out.append({"id": word_id(stem, key, i, label), "label": label, "writer": f"iam{s['user_id']}", "form": s.get("word_form", ""),
                        "strokes": pen_strokes([p for j, p in enumerate(s["word_stroke"]) if j in at])})
    return out


def one_writer(group):
    done = standardize([{"text": w["label"], "strokes": w["strokes"], "frame": 0, "style": None, "writer": w["writer"], "source": "iam",
                         "license": "IAM-OnDB (research only, registration) via DeepWriting (CC BY-NC-SA 4.0)"} for w in group])
    return [{**w, "strokes": d["strokes"], "author": d["author"]} for w, d in zip(group, done)]


def main():
    p = argparse.ArgumentParser(description="the IAM-OnDB words of DeepWriting's json release, cut into words and split as ScribeTokens publishes "
                                            "them, on the frame of our own handwriting: one .hand.parquet per split")
    p.add_argument("--json", default="data/deepwriting/extended/Iamondb Dataset", help="the 'Iamondb Dataset' folder of extended_dataset.zip")
    p.add_argument("--split", default="data/scribetokens", help="train.txt, val.txt and test.txt of ScribeTokens' data/deepwriting/split")
    p.add_argument("--out", default="data/iam_{}.hand.parquet")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    args = p.parse_args()
    split = {i: s for s in SPLITS for i in open(os.path.join(args.split, f"{s}.txt")).read().split()}
    found = [w for f in sorted(glob.glob(os.path.join(args.json, "*", "*", "*.json"))) for w in words(f)]
    missing = set(split) - {w["id"] for w in found}
    print(f"{len(found)} words from {len({w['writer'] for w in found})} writers; {len(split) - len(missing)} of {len(split)} split ids found")
    if missing:
        raise SystemExit(f"{len(missing)} split ids not found, e.g. {sorted(missing)[:3]}")
    by_writer = {}
    for w in found:
        if w["id"] in split:
            by_writer.setdefault(w["writer"], []).append(w)
    with ProcessPoolExecutor(args.workers) as pool:
        done = [w for g in pool.map(one_writer, by_writer.values()) for w in g]
    for s in SPLITS:
        rows = sorted((w for w in done if split[w["id"]] == s), key=lambda w: w["id"])
        save_strokes(rows, args.out.format(s), 2e-3, "words")
        print(f"{s}: {len(rows)} words, {len({w['writer'] for w in rows})} writers -> {args.out.format(s)}")


if __name__ == "__main__":
    main()
