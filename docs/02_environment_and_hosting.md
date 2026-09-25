# Environment & Hosting

## Machine
- Apple **M4** (macOS, darwin), zsh shell.
- Python 3.12 (Homebrew `/opt/homebrew/...`), project venv at `project-root/.venv`
  (created with `uv venv --python 3.12`).
- TF stack: `tensorflow==2.16.2`, `tensorflow-metal`, pandas, scipy, scikit-learn,
  numpy, PyYAML. Ugly but functional math stack: Keras 3 + `.keras`/`.h5`.

## Non-negotiable: CPU-only training
- `export TRAIN_CPU=1` hides the GPU (`tf.config.set_visible_devices([], "GPU")`).
- **tensorflow-metal's LSTM/conv gradient kernels are numerically unstable on M4**:
  loss explodes to 1e4, val acc collapses, at ANY lr/batch/class-weight/smoothing.
  Identical script on CPU trains cleanly (val 0.14 → 0.49+, train 0.90). Proven on
  2026-09-23 by divergence of every Metal run vs clean CPU run.
- Always set it: `TRAIN_CPU=1 .venv/bin/python -u scripts/train_shl.py ...`

## Keras-3 standalone-script quirk
- Standalone TF/Keras scripts error with `dtype='string'` (Keras 3 + TF2.16 mismatch).
  Feature/model work therefore lives in `train_shl.py` / `eval_cross.py` /
  `ensemble_eval.py` (which serialize features internally), NOT standalone TF scripts.
- venv has no `pip` binary: use `.venv/bin/python -m pip ...`.

## External SSD = exFAT (critical)
- Data lives on **`/Volumes/Extreme SSD`** (1.8 TB; ~1.6 TB free after dataset move).
- Filesystem is **exFAT** → macOS writes AppleDouble `._*` files on it, and **git
  pack-index breaks there**. Workarounds used:
  - `git clone` to `/tmp` (APFS), then `cp -R` to the SSD.
  - Cleanup: `find <dir> -name "._*" -delete`.
- `datasets/` at `project-root/` is a **symlink → `/Volumes/Extreme SSD/sigma_data/datasets`**.
- System volume now ~29 GB free after moving `datasets/` off it.

## Kaggle
- CLI 2.2.4 installed via `.venv/bin/python -m pip install kaggle`.
- API token: `~/.kaggle/access_token` (chmod 600), user `udaykamboj`.
- Username-based auth (`kaggle datasets files/download ...` with the token).

## Git
- Repo: **`github.com/udaykamboj/sigma`** (private), branch `main`.
- First commit `f505ca6` (2026-09-25) — initial pipeline + vendored model.
- Policy (`.gitignore`): NOT tracked — `datasets/` (SSD symlink), `outputs/`
  (run logs + experiments incl. `*.h5`), `.venv/`, `*.npz`, `*.zip`. Tracked: scripts,
  configs, src, research/, docs/, README, plan docs. Commit at each checkpoint and push.