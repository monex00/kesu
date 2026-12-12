# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "torch>=2.7",
#     "numpy",
#     "matplotlib",
#     "pyarrow",
#     "scipy",
#     "pillow",
#     "huggingface_hub",
#     "anywidget",
#     "transformers>=4.49",
#     "sentencepiece",
#     "protobuf",
# ]
# ///

import marimo

__generated_with = "0.17.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    mo.md(
        r"""
        # kesu · erase and redraw, on molab

        The drawing model (`sketch.pt`, 54M) is fine-tuned to draw what is missing from a drawing: the strokes that
        stay come first, then a mark, then the strokes to draw. It learns from Quick, Draw! (Google, CC BY 4.0) with a
        part erased, or with a second drawing added and the caption "<first> with <second>" (`inpaint.py`).

        1. clone `monex00/kesu` at a branch, fetch `sketch.pt` and the text tower from the release;
        2. the drawings: the first recognized drawings of each of the 345 categories, and their vectors (SigLIP 2);
        3. fine-tune, checkpoints to a private Hugging Face repo;
        4. try it: a pad to draw on, rub strokes out and have a model draw what is missing (works before training too,
           with `sketch.pt`, which only continues what it sees);
        5. held-out drawings with a part erased, redrawn by both models.

        The Hugging Face token comes from the `HF_TOKEN` environment variable or the password field below; it is never
        printed or saved in the notebook.
        """
    )
    return (mo,)


@app.cell
def _():
    import os
    import shutil
    import subprocess
    import sys
    import time
    import urllib.request
    from pathlib import Path
    return Path, os, shutil, subprocess, sys, time, urllib


@app.cell
def _(mo):
    branch = mo.ui.text(value="sketch-inpaint", label="branch of monex00/kesu")
    token_box = mo.ui.text(kind="password", label="HF token (only if HF_TOKEN is not set)")
    mo.hstack([branch, token_box])
    return branch, token_box


@app.cell
def _(os, token_box):
    def hf_token():
        token = os.environ.get("HF_TOKEN") or token_box.value
        if not token:
            raise RuntimeError("no Hugging Face token: set HF_TOKEN or fill the password field")
        return token
    return (hf_token,)


@app.cell
def _(Path, branch, os, shutil, subprocess):
    # KESU_DIR points at an existing checkout (a local run); otherwise the branch is cloned or updated in ~/kesu
    REPO = Path(os.environ.get("KESU_DIR", Path.home() / "kesu")).resolve()
    if "KESU_DIR" not in os.environ:
        if not (REPO / ".git").exists():
            shutil.rmtree(REPO, ignore_errors=True)
            subprocess.run(["git", "clone", "--branch", branch.value, "https://github.com/monex00/kesu.git", str(REPO)], check=True)
        else:
            subprocess.run(["git", "-C", str(REPO), "fetch", "origin", branch.value], check=True)
            subprocess.run(["git", "-C", str(REPO), "checkout", "-B", branch.value, f"origin/{branch.value}"], check=True)
    commit = subprocess.run(["git", "-C", str(REPO), "log", "-1", "--format=%h %s"], capture_output=True, text=True).stdout.strip()
    commit
    return (REPO,)


@app.cell
def _(REPO, hf_token, mo, urllib):
    import torch
    from huggingface_hub import HfApi, hf_hub_download

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    _release = "https://github.com/greydanus/pengpt/releases/download/models-2026-11-16/"
    for _f in ("sketch.pt", "siglip-text.npz"):
        if not (REPO / "out/release" / _f).exists():
            (REPO / "out/release").mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(_release + _f, REPO / "out/release" / _f)
    DATA, CHECKPOINTS = "monex00/kesu-data", "monex00/kesu-checkpoints"
    hf_api = lambda: HfApi(token=hf_token())
    mo.md(f"torch {torch.__version__} · {torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'no GPU'} · `sketch.pt` and the "
          f"text tower ready")
    return CHECKPOINTS, DATA, DEVICE, hf_api, hf_hub_download


@app.cell
def _(mo):
    per = mo.ui.number(start=10, stop=5000, value=500, label="drawings a category")
    data_button = mo.ui.switch(label="get the drawings")
    mo.vstack([mo.md("**The drawings.** Fetched from the private data repo if they are there; otherwise read from Quick, Draw! "
                     "(`tools/quickdraw.py`), seen by SigLIP 2 (`inpaint.py vectors`) and uploaded. Turn the switch on, then run "
                     "the cell below if it does not start by itself."), mo.hstack([per, data_button])])
    return data_button, per


@app.cell
def _(DATA, REPO, data_button, hf_api, hf_hub_download, hf_token, mo, per, shutil, subprocess, sys):
    mo.stop(not data_button.value)
    FILE = "data/quickdraw.sketch.parquet"
    _names = {FILE: f"quickdraw/{per.value}/quickdraw.sketch.parquet",
              "data/quickdraw.vectors.parquet": f"quickdraw/{per.value}/quickdraw.vectors.parquet"}
    try:
        for _path, _file in _names.items():
            (REPO / _path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(hf_hub_download(DATA, _file, repo_type="dataset", token=hf_token()), REPO / _path)
        _how = "fetched from the data repo"
    except Exception:
        subprocess.run([sys.executable, "tools/quickdraw.py", "--per", str(per.value), "--out", FILE], cwd=REPO, check=True)
        subprocess.run([sys.executable, "inpaint.py", "vectors", "--dataset", FILE], cwd=REPO, check=True)
        _api = hf_api()
        for _path, _file in _names.items():
            _api.upload_file(path_or_fileobj=str(REPO / _path), path_in_repo=_file, repo_id=DATA, repo_type="dataset")
        _how = "read from Quick, Draw!, seen by SigLIP 2 and uploaded"
    mo.md(f"`{FILE}`: {_how}")
    return (FILE,)


@app.cell
def _(mo):
    run_name = mo.ui.text(value="inpaint_qd", label="run")
    steps = mo.ui.number(start=10, stop=100_000, value=3000, label="steps")
    lr_scale = mo.ui.number(start=0.01, stop=1.0, step=0.01, value=0.1, label="learning rate x")
    upload_every = mo.ui.number(start=1, stop=120, value=10, label="upload every (minutes)")
    train_button = mo.ui.switch(label="train")
    mo.vstack([mo.md("**Fine-tune** `sketch.pt` to inpaint (`inpaint.py train`), its learning rates scaled down. Turn the switch on, "
                     "then run the cell below if it does not start by itself; turn it off when done."),
               mo.hstack([run_name, steps, lr_scale, upload_every]), train_button])
    return lr_scale, run_name, steps, train_button, upload_every


@app.cell
def _(CHECKPOINTS, DEVICE, FILE, REPO, hf_api, lr_scale, mo, run_name, steps, subprocess, sys, time, train_button, upload_every):
    mo.stop(not train_button.value)
    _out = f"out/{run_name.value}"
    _k = lr_scale.value
    _args = [sys.executable, "inpaint.py", "train", "--dataset", FILE, "--out_dir", _out, "--steps", str(steps.value),
             "--batch_tokens", "65536", "--pad", "16", "--learning_rate", str(6e-3 * _k), "--embedding_lr", str(6e-3 * _k),
             "--matrix_lr", str(0.04 * _k), "--warmup", "100", "--eval_every", "500", "--sample_every", "1000",
             "--showcase", "cat|bicycle|house", "--keep", "true", "--device", DEVICE]
    if (REPO / _out / "last.pt").exists():
        _args += ["--resume", f"{_out}/last.pt"]
    _api, _log = hf_api(), REPO / _out / "train.log"
    _log.parent.mkdir(parents=True, exist_ok=True)

    def _upload(final=False):
        _api.upload_folder(repo_id=CHECKPOINTS, folder_path=str(REPO / _out), path_in_repo=run_name.value,
                           allow_patterns=["best.pt", "last.pt", "metrics.jsonl", "train.log", "progress/*.png"],
                           commit_message=f"{run_name.value}: {'final' if final else 'progress'} at {time.strftime('%Y-%m-%d %H:%M:%S')}")

    with open(_log, "a") as _f:
        _p = subprocess.Popen(_args, cwd=REPO, stdout=_f, stderr=subprocess.STDOUT)
        _last = time.time()
        while _p.poll() is None:
            time.sleep(20)
            if time.time() - _last > 60 * upload_every.value:
                _upload()
                _last = time.time()
    _upload(final=True)
    mo.md(f"run `{run_name.value}` ended with code {_p.returncode}; the last lines of its log:\n\n```\n"
          + "\n".join(_log.read_text(errors="replace").splitlines()[-12:]) + "\n```")
    return


@app.cell
def _(mo):
    pad_button = mo.ui.switch(label="open the pad", value=True)
    mo.vstack([mo.md("**Try it.** Draw, or write what you want and press *draw* on the empty pad. With the *eraser* touch the strokes to "
                     "take away, then press *draw* again: the new ink is pink. To add something, change the words (`cat with hat`). "
                     "Run the cell below again after training: the new model joins the list."), pad_button])
    return (pad_button,)


@app.cell
def _(CHECKPOINTS, DEVICE, REPO, hf_hub_download, hf_token, mo, pad_button, run_name, shutil, sys):
    mo.stop(not pad_button.value)
    sys.path[:0] = [str(REPO), str(REPO / "inference"), str(REPO / "tools")]
    import inpaint as I
    import pengpt as P
    from sketchpad import Pad

    I.text_tower(str(REPO / "out/release/siglip-text.npz"))
    _tuned = REPO / f"out/{run_name.value}/best.pt"
    if not _tuned.exists():
        try:
            _got = hf_hub_download(CHECKPOINTS, f"{run_name.value}/best.pt", token=hf_token())
            _tuned.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(_got, _tuned)
        except Exception:
            pass  # not trained yet
    MODELS = {}
    for _name, _path, _mark in (("sketch.pt", REPO / "out/release/sketch.pt", False), (run_name.value, _tuned, True)):
        if _path.exists():
            _model, _ds, _, _ = P.load_for_sampling(str(_path), DEVICE)
            MODELS[_name] = (_model.eval(), _ds, _mark)
    pad = mo.ui.anywidget(Pad(MODELS))
    pad
    return I, MODELS, P


@app.cell
def _(mo):
    show_button = mo.ui.switch(label="redraw held-out drawings")
    mo.vstack([mo.md("**Look.** Held-out drawings with a part erased, drawn again by each model on the pad's list. The figure goes to "
                     "the run's folder in the checkpoint repo."), show_button])
    return (show_button,)


@app.cell
def _(CHECKPOINTS, FILE, I, MODELS, P, REPO, hf_api, mo, run_name, show_button):
    mo.stop(not show_button.value)
    import matplotlib.pyplot as plt
    import numpy as np
    from strokes import StrokeFile, held_out

    _f = StrokeFile(str(REPO / FILE))
    _rows = []
    for _j in np.random.default_rng(0).permutation(np.flatnonzero(held_out(_f, 50))):
        _split = I.cut(P.centred(_f.strokes(int(_j))), np.random.default_rng(int(_j)), tail=0)
        if _split:
            _rows.append((_f.tables["label"][_f.cols["label"][_j]], *_split))
        if len(_rows) == 10:
            break
    _fig, _axes = plt.subplots(len(_rows), 1 + len(MODELS), figsize=(2.8 * (1 + len(MODELS)), 2.6 * len(_rows)), squeeze=False)
    for _line, (_label, _kept, _gone) in zip(_axes, _rows):
        _drawn = [(f"{_label}: the part erased", _gone, "#bbbbbb")]
        _drawn += [(_name, I.redraw(_m, _ds, _kept, _label, seed=1, mark=_mark), "#d6336c") for _name, (_m, _ds, _mark) in MODELS.items()]
        for _ax, (_title, _ink, _color) in zip(_line, _drawn):
            for _strokes, _c in ((_kept, "k"), (_ink, _color)):
                for _s in _strokes:
                    _ax.plot(_s[:, 0], -_s[:, 1], color=_c, lw=1.2)
            _ax.set_title(_title, fontsize=8), _ax.set_aspect("equal"), _ax.axis("off")
    _path = REPO / f"out/{run_name.value}/redraw.png"
    _path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(), plt.savefig(_path, dpi=110)
    hf_api().upload_file(path_or_fileobj=str(_path), path_in_repo=f"{run_name.value}/redraw.png", repo_id=CHECKPOINTS)
    _fig
    return


if __name__ == "__main__":
    app.run()
