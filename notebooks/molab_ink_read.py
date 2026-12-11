# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "torch>=2.7",
#     "numpy",
#     "matplotlib",
#     "pyarrow",
#     "scipy",
#     "huggingface_hub",
#     "wordfreq",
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
        # kesu · reading handwriting on molab

        A pen model can tell which of a few words a piece of ink spells, but someone has to propose the words.
        Here a small ink-to-letters reader (CTC, under a million parameters) is trained on the IAM-OnDB training
        words to propose them, and the pen models (`hand.pt`, and `iam_d02` trained on IAM) choose among them.

        1. clone `monex00/kesu` at a branch, fetch the IAM words and the pen models from the private repos;
        2. train the transcriber, checkpoints to a private Hugging Face repo;
        3. on the test words, whole and half written: how often the true word is proposed, and how often it is read.

        This notebook is public on molab. It shows numbers only, never ink: IAM-OnDB and DeepWriting are
        not to be redistributed. The Hugging Face token comes from the `HF_TOKEN` environment variable or
        the password field below; it is never printed or saved in the notebook.
        """
    )
    return (mo,)


@app.cell
def _():
    import json
    import os
    import shutil
    import subprocess
    import sys
    import time
    import urllib.request
    from pathlib import Path
    return Path, json, os, shutil, subprocess, sys, time, urllib


@app.cell
def _(mo):
    branch = mo.ui.text(value="ink-read", label="branch of monex00/kesu")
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
def _(mo):
    import torch

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    mo.md(f"torch {torch.__version__} · {torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'no GPU'}")
    return (DEVICE,)


@app.cell
def _(REPO, hf_token, mo, shutil, urllib):
    # the IAM words (tools/iam.py, ScribeTokens' split) and iam_d02 from the private repos; hand.pt from the release
    from huggingface_hub import HfApi, hf_hub_download

    IAM = {_s: f"data/iam_{_s}.hand.parquet" for _s in ("train", "val", "test")}
    _wanted = {_p: ("monex00/kesu-data", f"iam/iam_{_s}.hand.parquet", "dataset") for _s, _p in IAM.items()}
    _wanted["out/iam_d02/best.pt"] = ("monex00/kesu-checkpoints", "iam_d02/best.pt", "model")
    for _path, (_repo, _file, _kind) in _wanted.items():
        if not (REPO / _path).exists():
            (REPO / _path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(hf_hub_download(_repo, _file, repo_type=_kind, token=hf_token()), REPO / _path)
    if not (REPO / "out/release/hand.pt").exists():
        (REPO / "out/release").mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve("https://github.com/greydanus/pengpt/releases/download/models-2026-11-16/hand.pt", REPO / "out/release/hand.pt")
    CHECKPOINTS = "monex00/kesu-checkpoints"
    hf_api = lambda: HfApi(token=hf_token())
    mo.md(f"IAM words, `hand.pt` and `iam_d02` ready; checkpoints and results go to the private model repo `{CHECKPOINTS}`")
    return CHECKPOINTS, IAM, hf_api


@app.cell
def _(mo):
    run_name = mo.ui.text(value="ctc_base", label="run")
    epochs = mo.ui.number(start=1, stop=300, value=40, label="epochs")
    width = mo.ui.dropdown(options=["128", "192", "256"], value="128", label="width")
    upload_every = mo.ui.number(start=1, stop=120, value=5, label="upload every (minutes)")
    train_button = mo.ui.switch(label="train")
    mo.vstack([mo.md("**Train the transcriber** (`tools/transcribe.py`) on the IAM training words, keeping the checkpoint that reads "
                     "the most validation words exactly (greedy, no dictionary). Turn the switch on, then run the cell below if it "
                     "does not start by itself; turn it off when done."),
               mo.hstack([run_name, epochs, width, upload_every]), train_button])
    return epochs, run_name, train_button, upload_every, width


@app.cell
def _(CHECKPOINTS, DEVICE, IAM, REPO, epochs, hf_api, mo, run_name, subprocess, sys, time, train_button, upload_every, width):
    mo.stop(not train_button.value)
    _out = f"out/{run_name.value}"
    _args = ["tools/transcribe.py", "--train", IAM["train"], "--val", IAM["val"], "--epochs", str(epochs.value), "--width", width.value,
             "--device", DEVICE, "--out", _out]
    _api, _log = hf_api(), REPO / _out / "train.log"
    _log.parent.mkdir(parents=True, exist_ok=True)

    def _upload(final=False):
        _files = [f for f in ("best.pt", "last.pt", "metrics.jsonl", "train.log") if (REPO / _out / f).exists()]
        _api.upload_folder(repo_id=CHECKPOINTS, folder_path=str(REPO / _out), path_in_repo=run_name.value, allow_patterns=_files,
                           commit_message=f"{run_name.value}: {'final' if final else 'progress'} at {time.strftime('%Y-%m-%d %H:%M:%S')}")

    _t0 = _last = time.time()
    with open(_log, "a") as _f:
        _p = subprocess.Popen([sys.executable, *_args], cwd=REPO, stdout=_f, stderr=subprocess.STDOUT)
        while _p.poll() is None:
            time.sleep(10)
            if time.time() - _last > 60 * upload_every.value:
                _upload()
                _last = time.time()
    _upload(final=True)
    _tail = "\n".join(_log.read_text(errors="replace").splitlines()[-12:])
    if _p.returncode:
        raise RuntimeError(f"training failed ({_p.returncode}):\n{_tail}")
    TRANSCRIBER = f"{_out}/best.pt"
    mo.md(f"trained in {(time.time() - _t0) / 60:.1f} min -> `{TRANSCRIBER}`, uploaded to `{CHECKPOINTS}/{run_name.value}`\n```\n{_tail}\n```")
    return (TRANSCRIBER,)


@app.cell
def _(REPO, json, mo, run_name):
    import matplotlib.pyplot as plt

    _m = REPO / "out" / run_name.value / "metrics.jsonl"
    mo.stop(not _m.exists(), mo.md("no metrics yet"))
    _rows = [json.loads(l) for l in _m.read_text().splitlines() if l.strip()]
    _fig, _ax = plt.subplots(1, 2, figsize=(10, 3))
    _ax[0].plot([r["epoch"] for r in _rows], [r["train_loss"] for r in _rows])
    _ax[0].set(xlabel="epoch", ylabel="CTC loss (training)")
    _ax[1].plot([r["epoch"] for r in _rows], [r["val_words_read"] for r in _rows])
    _ax[1].set(xlabel="epoch", ylabel="validation words read exactly")
    mo.vstack([mo.md(f"best: {max(r['val_words_read'] for r in _rows):.1%} of validation words read exactly, alone"), _fig])
    return


@app.cell
def _(mo):
    read_button = mo.ui.switch(label="propose and read the test words")
    mo.vstack([mo.md("**Read.** 500 test words, whole and cut at 30/50/70% of their ink: the transcriber ranks the 50,000 most "
                     "common English words (plus how common each is), and each pen model chooses among the first 32. "
                     "The table is also uploaded next to the checkpoint."), read_button])
    return (read_button,)


@app.cell
def _(CHECKPOINTS, DEVICE, IAM, REPO, TRANSCRIBER, hf_api, mo, read_button, run_name, subprocess, sys):
    mo.stop(not read_button.value or TRANSCRIBER is None)
    _out = f"out/{run_name.value}/propose.md"
    _log = REPO / "out" / run_name.value / "propose.log"
    with open(_log, "w") as _f:
        _done = subprocess.run([sys.executable, "tools/propose.py", "out/release/hand.pt", "out/iam_d02/best.pt", "--transcriber", TRANSCRIBER,
                                "--device", DEVICE, "--train", IAM["train"], "--tune", IAM["val"], "--test", IAM["test"], "--words", "500",
                                "--out", _out], cwd=REPO, stdout=_f, stderr=subprocess.STDOUT)
    hf_api().upload_folder(repo_id=CHECKPOINTS, folder_path=str(REPO / "out" / run_name.value), path_in_repo=run_name.value,
                           allow_patterns=["propose.md", "propose.log"], commit_message=f"{run_name.value}: proposals and readings")
    mo.md((REPO / _out).read_text() if not _done.returncode else f"failed:\n```\n{_log.read_text()[-3000:]}\n```")
    return


if __name__ == "__main__":
    app.run()
