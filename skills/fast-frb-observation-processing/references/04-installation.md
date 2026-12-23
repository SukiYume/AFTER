# Installation and Validation

## AFTER

AFTER needs 64-bit Python 3.10 or newer. Use the environment the user names, or a new virtual environment inside the checkout:

```bash
git clone https://github.com/SukiYume/AFTER.git AFTER
cd AFTER
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

In Windows PowerShell, create the environment with `python -m venv .venv` and activate it with `.\.venv\Scripts\Activate.ps1`. For CUDA or ROCm, install `torch` and `torchvision` from the official PyTorch index before the requirements. Set `DATA_PROCESSING_ROOT` permanently to the absolute path of the repository.

The installation is valid when each of these commands exits 0 from the repository root in that environment:

```bash
python -c "import torch, torchvision; d = 'cuda' if torch.cuda.is_available() else 'cpu'; print(torch.__version__, d, torch.rand(1, device=d))"
python -c "from after import DEFAULT_GAIN_CSV, DEFAULT_CAL_NPZ, DEFAULT_DETECTOR_MODEL as m; assert all(p.is_file() for p in (DEFAULT_GAIN_CSV, DEFAULT_CAL_NPZ, m))"
python -c "from calibration import process_one_burst; from cut_burst_data import cut_one_burst"
python batch_processing/batch_cut_burst_data.py --help
python batch_processing/batch_calibration.py --help
python -m after.burst_detect --help
python -m after.burst_analysis --help
python -m after.burst_sync_rm --help
python -m after.burst_dashboard --help
```

## This Skill

Copy the complete directory `skills/fast-frb-observation-processing`, with `agents/`, `references/`, and `scripts/`, into the skill directory of the agent host, such as `~/.agents/skills/`.
