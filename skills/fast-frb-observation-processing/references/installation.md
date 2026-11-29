# Installation and validation

## Install AFTER

Requires Git, 64-bit Python 3.10+ with `venv` and `pip`, and network access. Use the user's named environment instead of `.venv` when supplied.

```bash
git clone https://github.com/SukiYume/AFTER.git AFTER
cd AFTER
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt
```

On Windows PowerShell: `python -m venv .venv`, `.\.venv\Scripts\Activate.ps1`, then the same two `pip` commands. For CUDA or ROCm GPU acceleration, install `torch` and `torchvision` from the official PyTorch installer first, then run `pip install -r requirements.txt`. Persist `DATA_PROCESSING_ROOT` as the absolute repository root.

## Validate installation

Run from the repository root in the activated environment; each command must exit 0:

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

## Install the skill

Copy the complete skill directory (including `agents/`, `references/`, and `scripts/`) from the repository root:

```bash
mkdir -p "$HOME/.agents/skills"
cp -R skills/fast-frb-observation-processing "$HOME/.agents/skills/"
```

On Windows PowerShell: `New-Item -ItemType Directory -Force (Join-Path $HOME ".agents\skills") | Out-Null; Copy-Item -Recurse -Force .\skills\fast-frb-observation-processing (Join-Path $HOME ".agents\skills")`. Verify `SKILL.md`, `agents/openai.yaml`, and all linked files in `references/` and `scripts/` exist.
