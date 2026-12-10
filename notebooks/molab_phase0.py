# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "torch>=2.7",
#     "numpy",
#     "matplotlib",
#     "pyarrow",
#     "scipy",
#     "Pillow>=10.1",
#     "transformers",
#     "huggingface_hub",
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
        # kesu · phase 0 on molab

        The training machine, tested end to end on the one public benchmark of the PenGPT paper
        (IAM-OnDB words of DeepWriting, ScribeTokens' split; paper appendix, table *PenGPT and ScribeTokens BPE*).

        1. clone `monex00/kesu` at a branch and fetch the IAM data from the private dataset repo `monex00/kesu-data`;
        2. score the released `hand.pt` on the test words, and read real and written ink with TrOCR;
        3. train the base recipe on the training words, checkpoints to a private Hugging Face repo;
        4. an idle probe: does a long cell survive molab's 90-minute idle shutdown?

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
    branch = mo.ui.text(value="eval", label="branch of monex00/kesu")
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
def _(REPO, mo, subprocess, sys, time):
    def sh(*args, log=None, timeout=None):
        """runs a repo script with this notebook's python, from the top of the repo; output to a log file, tail returned"""
        log = REPO / "out" / "logs" / (log or f"{args[0].replace('/', '_')}.log")
        log.parent.mkdir(parents=True, exist_ok=True)
        t = time.time()
        with open(log, "w") as f:
            done = subprocess.run([sys.executable, *args], cwd=REPO, stdout=f, stderr=subprocess.STDOUT, timeout=timeout)
        tail = "\n".join(l for l in log.read_text(errors="replace").splitlines() if "warn" not in l.lower())[-3000:]
        if done.returncode:
            raise RuntimeError(f"{' '.join(args)} failed ({done.returncode}) after {time.time() - t:.0f}s:\n{tail}")
        return mo.md(f"`{' '.join(args)}` · {time.time() - t:.0f}s · log `{log.relative_to(REPO)}`\n```\n{tail}\n```")
    return (sh,)


@app.cell
def _(mo):
    import torch

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU"
    mo.md(f"torch {torch.__version__} · {gpu} · {torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GB" if torch.cuda.is_available() else f"torch {torch.__version__} · {gpu}")
    return


@app.cell
def _(REPO, hf_token, sh, shutil):
    # IAM-OnDB words of DeepWriting, ScribeTokens' split, as tools/iam.py writes them; kept in the private dataset repo
    from huggingface_hub import hf_hub_download

    IAM = {_s: f"data/iam_{_s}.hand.parquet" for _s in ("train", "val", "test")}
    for _s, _path in IAM.items():
        if not (REPO / _path).exists():
            _got = hf_hub_download("monex00/kesu-data", f"iam/iam_{_s}.hand.parquet", repo_type="dataset", token=hf_token())
            (REPO / _path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(_got, REPO / _path)
    sh("pengpt.py", "check", "--dataset", ",".join(IAM.values()), log="iam_check.log")
    return (IAM,)


@app.cell
def _(REPO, urllib):
    RELEASE = REPO / "out" / "release"
    RELEASE.mkdir(parents=True, exist_ok=True)
    if not (RELEASE / "hand.pt").exists():
        urllib.request.urlretrieve("https://github.com/greydanus/pengpt/releases/download/models-2026-11-16/hand.pt", RELEASE / "hand.pt")
    HAND = "out/release/hand.pt"
    return (HAND,)


@app.cell
def _(HAND, IAM, sh):
    # the released model on the test words, nats per pen move; locally on CPU this was 0.9116 (paper's base model: 0.906)
    sh("tools/legible.py", HAND, "--dataset", IAM["train"], "--test", IAM["test"], "--fit_only", "--out", "out/phase0/iam_fit_hand.md", log="iam_fit_hand.log")
    return


@app.cell
def _(mo):
    read_button = mo.ui.switch(label="read the test words with TrOCR")
    mo.vstack([mo.md("**TrOCR.** All 4,614 test words, real ink and `hand.pt`'s, most likely and sampled at temperature 1. "
                     "Paper: real test ink 77.7% read exactly; the base model (never saw IAM) 56.6% sampled."), read_button])
    return (read_button,)


@app.cell
def _(HAND, IAM, mo, read_button, sh):
    mo.stop(not read_button.value)
    _common = (HAND, "--dataset", IAM["train"], "--test", IAM["test"], "--each", "4614")
    mo.vstack([sh("tools/legible.py", *_common, "--out", "out/phase0/iam_legible_greedy.md", log="iam_legible_greedy.log"),
               sh("tools/legible.py", *_common, "--sampled", "--out", "out/phase0/iam_legible_sampled.md", log="iam_legible_sampled.log")])
    return


@app.cell
def _(hf_token, mo):
    def hf_api():
        from huggingface_hub import HfApi

        return HfApi(token=hf_token())

    CHECKPOINTS = "monex00/kesu-checkpoints"
    mo.md(f"checkpoints go to the private model repo `{CHECKPOINTS}`, under the run's name")
    return CHECKPOINTS, hf_api


@app.cell
def _(mo):
    run_name = mo.ui.text(value="iam_base", label="run")
    steps = mo.ui.number(start=100, stop=200_000, step=100, value=30_000, label="steps")
    dropout = mo.ui.dropdown(options=["0", "0.2"], value="0", label="dropout")
    upload_every = mo.ui.number(start=1, stop=120, value=10, label="upload every (minutes)")
    train_button = mo.ui.switch(label="train")
    mo.vstack([mo.md("**Train** the base handwriting recipe (`--profile a100`, preset `mix`) on the training words, keeping the "
                     "checkpoint with the lowest loss on the validation words, as in the paper's appendix. Paper, grid 0.02: "
                     "0.800 nats a pen move and 58.9% read exactly (mean of two seeds); with dropout 0.2, 0.775 and 69.0%. "
                     "Resumes from `last.pt` when the run's folder has one (after a restart: download it from the hub first)."),
               mo.hstack([run_name, steps, dropout, upload_every]), train_button])
    return dropout, run_name, steps, train_button, upload_every


@app.cell
def _(CHECKPOINTS, IAM, REPO, dropout, hf_api, mo, run_name, steps, subprocess, sys, time, train_button, upload_every):
    mo.stop(not train_button.value)
    _out = f"out/{run_name.value}"
    _args = ["pengpt.py", "train", "--profile", "a100", "--dataset", IAM["train"], "--test", IAM["val"], "--steps", str(steps.value),
             "--dropout", dropout.value, "--showcase", "kesu erases a word|and writes it again", "--showcase_source", "",
             "--out_dir", _out]
    if (REPO / _out / "last.pt").exists():
        _args += ["--resume", f"{_out}/last.pt"]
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
    _tail = "\n".join(_log.read_text(errors="replace").splitlines()[-25:])
    if _p.returncode:
        raise RuntimeError(f"training failed ({_p.returncode}):\n{_tail}")
    TRAINED = f"{_out}/best.pt"
    mo.md(f"trained in {(time.time() - _t0) / 60:.1f} min -> `{TRAINED}`, uploaded to `{CHECKPOINTS}/{run_name.value}`\n```\n{_tail}\n```")
    return (TRAINED,)


@app.cell
def _(REPO, json, mo, run_name):
    import matplotlib.pyplot as plt

    _m = REPO / "out" / run_name.value / "metrics.jsonl"
    mo.stop(not _m.exists(), mo.md("no metrics yet"))
    _rows = [json.loads(l) for l in _m.read_text().splitlines() if l.strip()]
    _fig, _ax = plt.subplots(1, 2, figsize=(10, 3))
    _ax[0].plot([r["step"] for r in _rows], [r["train_loss"] for r in _rows], label="train")
    _ax[0].plot([r["step"] for r in _rows], [r["test_loss"] for r in _rows], label="validation")
    _ax[0].set(xlabel="step", ylabel="nats a token"); _ax[0].legend()
    _ax[1].plot([r["step"] for r in _rows], [r.get("word_score") for r in _rows])
    _ax[1].set(xlabel="step", ylabel="validation, nats a pen move")
    _best = min(_rows, key=lambda r: r["test_loss"])
    mo.vstack([mo.md(f"best validation at step {_best['step']}: {_best.get('word_score', float('nan')):.4f} nats a pen move"), _fig])
    return


@app.cell
def _(IAM, TRAINED, mo, sh):
    # the trained model on the test words: nats a pen move and TrOCR on samples at temperature 1, the paper's two numbers
    mo.stop(TRAINED is None)
    _read = sh("tools/legible.py", TRAINED, "--dataset", IAM["train"], "--test", IAM["test"], "--each", "4614", "--sampled",
       "--out", f"{TRAINED.rsplit('/', 1)[0]}/legible_sampled.md", log="trained_legible.log")
    _read
    return


@app.cell
def _(mo):
    probe_minutes = mo.ui.number(start=10, stop=600, value=150, label="minutes")
    probe_button = mo.ui.switch(label="start the idle probe")
    mo.vstack([mo.md("**Idle probe.** One cell that runs for longer than 90 minutes with nobody touching the page, writing a "
                     "heartbeat to the hub every 5 minutes. If the heartbeats stop before the end, molab shut the session down."),
               mo.hstack([probe_minutes, probe_button])])
    return probe_button, probe_minutes


@app.cell
def _(CHECKPOINTS, hf_api, json, mo, probe_button, probe_minutes, time):
    mo.stop(not probe_button.value)
    _api, _t0, _beats = hf_api(), time.time(), []
    while time.time() - _t0 < 60 * probe_minutes.value:
        _beats.append(time.strftime("%Y-%m-%d %H:%M:%S"))
        _api.upload_file(path_or_fileobj=json.dumps({"started": _beats[0], "beats": _beats}).encode(), path_in_repo="probe/heartbeat.json",
                         repo_id=CHECKPOINTS, commit_message=f"heartbeat {len(_beats)}")
        time.sleep(300)
    mo.md(f"survived {(time.time() - _t0) / 60:.0f} minutes, {len(_beats)} heartbeats")
    return


if __name__ == "__main__":
    app.run()
