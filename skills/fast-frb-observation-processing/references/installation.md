# Installation and validation

Read this reference when the request is to install AFTER or this skill, or to validate an existing installation.

## Install AFTER

AFTER needs Git, a 64-bit Python 3.10 or newer with `venv` and `pip`, and network access to GitHub and the Python package index. When no checkout exists, clone it and create an environment; use the environment the user names instead of `.venv` when one is given.

```bash
git clone https://github.com/SukiYume/AFTER.git AFTER
cd AFTER
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt
```

On Windows PowerShell the second half is `python -m venv .venv`, `.\.venv\Scripts\Activate.ps1`, and the same two `pip` commands. CPU execution needs nothing more. For NVIDIA CUDA or AMD ROCm acceleration, install `torch` and `torchvision` first with the command the official PyTorch installer gives for the platform, then run the requirements command; the unversioned `torch` entries in `requirements.txt` keep that build. The clone already contains the detector checkpoint, the noise-calibration reference, and the beam-gain table.

Persist `DATA_PROCESSING_ROOT` as the absolute path of the repository root so that later sessions find the checkout.

## Validate the installation

Run these from the repository root in the activated environment. Each must exit with status 0; report the ones that fail with their output. Validation-only work uses the existing checkout and environment.

```bash
python -c "import numpy, scipy, h5py, astropy, matplotlib, pandas, seaborn, numba, cv2, torch, torchvision, ultralytics; print('dependency imports OK')"
python -c "import torch; device = 'cuda' if torch.cuda.is_available() else 'cpu'; print(f'torch={torch.__version__}, device={device}'); print(torch.rand(1, device=device))"
python -c "from after import DEFAULT_GAIN_CSV, DEFAULT_CAL_NPZ, DEFAULT_DETECTOR_MODEL; paths = (DEFAULT_GAIN_CSV, DEFAULT_CAL_NPZ, DEFAULT_DETECTOR_MODEL); assert all(p.is_file() for p in paths), paths; print('runtime assets OK')"
python -m compileall -q after batch_processing calibration.py cut_burst_data.py
python -c "from calibration import process_one_burst; from cut_burst_data import cut_one_burst; print('compatibility imports OK')"
python batch_processing/batch_cut_burst_data.py --help
python batch_processing/batch_calibration.py --help
python -m after.burst_detect --help
python -m after.burst_analysis --help
python -m after.burst_sync_rm --help
python -m after.burst_dashboard --help
```

## Install and validate the skill

Codex discovers user skills under `~/.agents/skills`. From the repository root, copy the complete skill folder, including `agents/`, `references/`, and `scripts/`:

```bash
mkdir -p "$HOME/.agents/skills"
cp -R skills/fast-frb-observation-processing "$HOME/.agents/skills/"
```

On Windows PowerShell use `Copy-Item -Recurse -Force .\skills\fast-frb-observation-processing (Join-Path $HOME ".agents\skills")` after creating that directory. Run an available skill validator on the installed copy, using `PYTHONUTF8=1` on Windows when needed. If the host lacks a validator, check by hand that the YAML metadata of `SKILL.md` and `agents/openai.yaml` parses and that every linked reference and script exists, then report that validation scope.

Read the installed skill directly during the installation task; a new Codex task discovers it, and a restarted app or CLI receives newly persisted environment variables.
