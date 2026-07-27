<h1 align="center">AFTER</h1>

<div align="center">

**AI-assisted FAST Transient End-to-end Reduction**

From confirmed burst TOAs to calibrated, reviewable FAST FRB measurements

[![AFTER](https://img.shields.io/badge/FAST%20FRB-AFTER-1f6feb)](https://github.com/SukiYume/AFTER)
[![GitHub Stars](https://img.shields.io/github/stars/SukiYume/AFTER.svg?label=Stars&logo=github)](https://github.com/SukiYume/AFTER/stargazers)
[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Codex Skill](https://img.shields.io/badge/Codex%20Skill-included-2ea44f)](skills/fast-frb-observation-processing/SKILL.md)
[![Related](https://img.shields.io/badge/Search-DRAFTS-da282a)](https://github.com/SukiYume/DRAFTS)

[Overview](#overview) ·
[Workflow](#after-workflow) ·
[Installation](#installation) ·
[Agent setup](#agent-one-prompt-setup) ·
[Quick start](#quick-start) ·
[Data contracts](#data-contracts) ·
[简体中文](README.zh-CN.md)

</div>

---

## Overview

**AFTER** is an **AI-assisted FAST Transient End-to-end Reduction** workflow
for post-search processing of FAST fast radio burst (FRB) observations. An
upstream search pipeline or an observer supplies confirmed candidate TOAs and
basic observation metadata; AFTER turns them into calibrated H5 products,
reviewed burst regions, physical measurements, diagnostic figures, result
tables, and an optional HTML observation dashboard.

AFTER covers the scientific workflow after candidate discovery:

1. cut burst-centered data from raw FAST FITS;
2. calibrate flux and polarization into Stokes I/Q/U/V;
3. detect burst regions with an AI model;
4. review or correct the proposed labels;
5. measure TOA, DM, RM, flux, fluence, width, bandwidth, SNR, and polarization;
6. export reviewable tables, plots, and dashboards.

AFTER complements search systems such as
[DRAFTS](https://github.com/SukiYume/DRAFTS). DRAFTS finds transient
candidates; AFTER reduces and characterizes the confirmed FAST bursts.

### Why AFTER

- **End-to-end post-search reduction** from TOA lists to science-ready tables;
- **Flexible entry points** from raw FITS, cut H5, calibrated H5, or labeled H5;
- **Flux and polarization calibration** with FAST beam gain and noise-cal data;
- **AI-assisted, human-verified labels** before physical measurements;
- **Reproducible data contracts** for cut, calibrated, detected, and analyzed products;
- **Batch and interactive operation** for large observing campaigns and individual review;
- **Codex skill support** for agent-guided setup, validation, staged execution, and handoff.

## AFTER workflow

```mermaid
flowchart LR
    A["Raw FAST FITS<br/>+ confirmed TOA / DM"] --> B["Cut<br/>burst-centered H5"]
    B --> C["Calibrate<br/>Stokes I/Q/U/V"]
    C --> D["AI detection<br/>candidate burst regions"]
    D --> E{"Human review"}
    E -->|"accept / correct"| F["H5 attrs['bursts']"]
    F --> G["Analyze<br/>DM / RM / flux / fluence / polarization"]
    G --> H["burst_results.csv<br/>diagnostic figures"]
    H --> I["Optional HTML dashboard"]
```

The pipeline is deliberately resumable. Start from the earliest product
available:

| Starting point | Required input | AFTER continues with |
|---|---|---|
| Raw FAST FITS | FITS directory, source, date, beam, DM, confirmed TOA seconds | Cut, calibrate, detect, review, analyze, export |
| Cut H5 | `.h5` files, matching `_0001.fits`, RA/DEC, calibration reference | Calibrate, detect, review, analyze, export |
| Calibrated H5 | `*_cal.h5`, detector model, output directory | Detect, review, analyze, export |
| Labeled calibrated H5 | `*_cal.h5` with H5 attr `bursts` | Verify labels, analyze, export, dashboard |
| Analysis table | `burst_results.csv` and optional diagnostic directory | Build or refresh the dashboard |

### Two scientific guardrails

1. **AFTER does not infer TOAs from filenames or quick-look images.** TOA
   seconds must come from the observer or an upstream search product.
2. **Automatic boxes are proposals, not final measurements.** Review accepted
   burst regions before running energy and polarization analysis.

## Repository layout

| Path | Role in AFTER |
|---|---|
| [`after/`](after/) | Importable single-observation package. Run its entry points from the repository root as `python -m after.<module>`. |
| [`calibration.py`](calibration.py) and [`cut_burst_data.py`](cut_burst_data.py) | Thin compatibility launchers that preserve the historical `python calibration.py` and `python cut_burst_data.py` commands and legacy imports. |
| [`after/cut_burst_data.py`](after/cut_burst_data.py) | Cut burst-centered H5 files from raw FAST FITS using TOA, DM, and beam metadata. |
| [`after/calibration.py`](after/calibration.py) and [`after/calibration_noise.py`](after/calibration_noise.py) | Flux/polarization and noise-diode calibration, downsampling, RFI masking, and calibrated H5 export. |
| [`after/burst_detect.py`](after/burst_detect.py) | Automatic, semi-automatic, or manual burst-region labeling; writes H5 `attrs["bursts"]`. |
| [`after/burst_analysis.py`](after/burst_analysis.py) | Measure DM, RM, polarization, flux, fluence, width, bandwidth, and SNR. |
| [`after/burst_sync_rm.py`](after/burst_sync_rm.py) | Search a common RM by combining multiple labeled calibrated H5 burst components. |
| [`after/burst_dashboard.py`](after/burst_dashboard.py) | Build a self-contained HTML observation dashboard from `burst_results.csv`. |
| [`after/burst_dm.py`](after/burst_dm.py), [`after/burst_pol.py`](after/burst_pol.py), and [`after/burst_properties.py`](after/burst_properties.py) | Scientific measurement modules used by the analysis stage. |
| [`after/rfi.py`](after/rfi.py), [`after/obs_metadata.py`](after/obs_metadata.py), and [`after/zenith_angle.py`](after/zenith_angle.py) | Shared RFI, observation-metadata, and FAST beam-gain helpers. |
| [`gain_para.csv`](gain_para.csv) | FAST beam gain parameters. |
| [`highcal_20201014_psr_tny.npz`](highcal_20201014_psr_tny.npz) | Default noise-calibration reference. |
| [`models/`](models/) | Current production burst-region detector checkpoint. |
| [`batch_processing/`](batch_processing/README.md) | Batch cutting, selected long-period cutting, legacy FITS conversion, and calibration wrappers. |
| [`tests/`](tests/) | Regression tests for calibration, detection, RM analysis, and dashboard generation. |
| [`skills/fast-frb-observation-processing/`](skills/fast-frb-observation-processing/) | Codex operating protocol for AFTER. |
| [`requirements.txt`](requirements.txt) | Python dependencies. |

Runtime assets stay at the repository root and are resolved from
[`after/__init__.py`](after/__init__.py), not from the caller's current working
directory:

- gain calibration: `gain_para.csv`;
- default noise-calibration table: `highcal_20201014_psr_tny.npz`;
- default detector checkpoint: `models/best_model_yolo11n_ema.pth`.

The two compatibility launchers delegate to the package without duplicating
scientific code. Configure single-observation constants in
`after/calibration.py` or `after/cut_burst_data.py`, then run either the
historical root command or the equivalent `python -m after.<module>` command
from the repository root.

## Installation

Linux/macOS:

```bash
git clone https://github.com/SukiYume/AFTER.git
cd AFTER
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt
```

Windows PowerShell:

```powershell
git clone https://github.com/SukiYume/AFTER.git
cd AFTER
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
python -m pip install -r requirements.txt
```

Install `torch` and `torchvision` with builds matching the target CUDA driver
when GPU detection is required. The following is a validated production stack,
not a claim that every newer combination is compatible:

| Validation target | Date | Python | PyTorch / CUDA build | torchvision | CuPy | Ultralytics | GPU / driver | Result |
|---|---|---|---|---|---|---|---|---|
| `compute13` calibration and inference | 2026-07-27 | 3.11.15 | 2.5.1+cu121 / 12.1 | 0.20.1+cu121 | 14.0.1 / runtime 12.9 (not required by AFTER) | 8.4.50 | NVIDIA L40 / 535.129.03 | imports, PyTorch CUDA tensor operation, and CuPy CUDA array operation passed |

The same environment reported NumPy 2.4.4, SciPy 1.16.3, Astropy 7.2.0, and
h5py 3.16.0. Record the actual environment beside every production output;
`requirements.txt` intentionally does not pin GPU wheels.

Core dependencies include NumPy, SciPy, h5py, Astropy, Matplotlib, pandas,
Seaborn, Numba, OpenCV, PyTorch, torchvision, and Ultralytics.

### Validate the installation

```bash
python -m compileall -q after batch_processing tests calibration.py cut_burst_data.py
python -c "from calibration import process_one_burst; from cut_burst_data import cut_one_burst; print('compatibility imports OK')"
python batch_processing/batch_cut_burst_data.py --help
python batch_processing/batch_calibration.py --help
python -m after.burst_detect --help
python -m after.burst_analysis --help
python -m after.burst_dashboard --help
python -m pytest -q
```

## Agent one-prompt setup

AFTER ships with an operating skill for Codex and other repository-aware
coding agents. Copy the following single instruction into the agent:

```text
Install and configure https://github.com/SukiYume/AFTER: clone or open the repository, install skills/fast-frb-observation-processing in your agent's skills directory (or read its SKILL.md directly if custom skills are unsupported), set DATA_PROCESSING_ROOT to the repository root, run the README post-install validation, and report every result before processing observation data.
```

For Codex, the bundled skill lives at:

```text
skills/fast-frb-observation-processing/
```

Manual Bash installation:

```bash
mkdir -p "${CODEX_HOME:-$HOME/.codex}/skills"
cp -R skills/fast-frb-observation-processing \
  "${CODEX_HOME:-$HOME/.codex}/skills/"
export DATA_PROCESSING_ROOT="$(pwd)"
```

Windows PowerShell:

```powershell
$codexRoot = if ($env:CODEX_HOME) {
    $env:CODEX_HOME
} else {
    Join-Path $HOME ".codex"
}
New-Item -ItemType Directory -Force (Join-Path $codexRoot "skills") | Out-Null
Copy-Item -Recurse -Force `
  .\skills\fast-frb-observation-processing `
  (Join-Path $codexRoot "skills")
$env:DATA_PROCESSING_ROOT = (Get-Location).Path
```

Persist `DATA_PROCESSING_ROOT` in the relevant shell profile or environment
configuration if agents should find AFTER in later sessions.

## Quick start

Run every command below from the repository root. The examples use generic
paths; replace `/path/to/...` with locations on your own workstation or compute
node.

The four batch wrappers, their input-table schemas, output layouts, and rerun
options are documented together in
[`batch_processing/README.md`](batch_processing/README.md).

### 1. Cut raw FAST FITS

For the historical constant-configured single-observation workflow, edit the
configuration block at the bottom of `after/cut_burst_data.py`, then run:

```bash
python cut_burst_data.py
```

Batch entry point:

```bash
python batch_processing/batch_cut_burst_data.py \
  --burst-txt /path/to/catalogs/FRBXXXX_Burst.txt \
  --output-root /path/to/after_runs/cut/FRBXXXX \
  --save-frb-name FRBXXXX \
  --segment-length 65536 \
  --workers 8
```

Start from [`batch_processing/Burst.example.txt`](batch_processing/Burst.example.txt)
or create a whitespace-separated table with this header:

```text
base project name date beam dm time
```

The wrapper groups events by raw-data path, date, beam, and DM; copies the first
matching beam FITS needed for calibration; cuts every supplied TOA; and writes
`obs_info.json`. If one date directory contains mixed beam, DM, or segment
length values, the top-level field is a list and each burst entry retains its
own values.

For selected long-period candidates with row-specific segment lengths:

```bash
python batch_processing/batch_cut_selected_long_period.py \
  --plan-txt /path/to/catalogs/Selected_LongPeriod_Burst.txt \
  --output-root /path/to/after_runs/long_period_cut \
  --workers 8
```

### 2. Convert legacy burst FITS

Use the compatibility converter when older burst cuts need the current H5
schema:

```bash
python batch_processing/fits_to_h5.py \
  --asd-root /path/to/legacy_burst_data \
  --output-root /path/to/after_runs/cut \
  --catalog-dir /path/to/catalogs
```

It copies matching `_0001.fits` calibration files and writes H5 products
compatible with `after.cut_burst_data`.

### 3. Calibrate

For the historical constant-configured single-observation workflow, edit
`BURST_DIR`, `OUTPUT_DIR`, RA/DEC, resolution, and worker settings at the bottom
of `after/calibration.py`, then run:

```bash
python calibration.py
```

The default `CAL_NPZ` already points to the repository-root
`highcal_20201014_psr_tny.npz`.

```bash
python batch_processing/batch_calibration.py \
  --root-dir /path/to/after_runs/cut \
  --cal-root /path/to/after_runs/calibrated \
  --dm-file /path/to/catalogs/h5_calibration_dm_file.txt \
  --cal-npz highcal_20201014_psr_tny.npz \
  --workers 8
```

Calibration catalog format:

```text
FRB_name DM RA DEC
```

Useful saved-resolution choices:

- omit `--down-time` and `--down-freq` for automatic, plot-friendly resolution;
- use `--down-time 1` to preserve raw time resolution for peak-flux comparisons;
- use `--down-freq 1` to preserve raw frequency channels for detailed spectral
  and RFI inspection.

Each burst beam requires its own matching `Mxx..._0001.fits`. Calibration fails
if that exact beam file is absent; it never substitutes M01 for another beam.
FFT RFI detection is the batch default. Pass `--no-rfi-fft` to select entropy
mode. Outputs are written below `<cal-root>/<FRB>/<date>/`.

### 4. Detect and review burst regions

Automatic mode:

```bash
python -m after.burst_detect \
  --mode auto \
  --cal-dir /path/to/after_runs/calibrated \
  --model-path models/best_model_yolo11n_ema.pth \
  --model-name yolo11n \
  --output-dir /path/to/after_runs/detections
```

Detection writes:

- H5 `attrs["bursts"]`, the label source used by analysis;
- `detections.json`, the resume and review ledger;
- `plots/*_det.png`, review images with the accepted regions.

Automatic and semi-automatic modes infer once from calibrated Stokes I. After
regions are confirmed, AFTER recomputes the analysis-style Stokes-I/V RFI union
from non-burst samples, writes the `burst_rfi_*` products, and saves the final
masked residual plot.

After confidence filtering, overly horizontal boxes are removed using
`--max-horizontal-aspect` (default `3`). Positive-area overlaps are reduced to
the largest region.

Use `--mode semi-auto` to revisit selected entries from `detections.json`, or
`--mode manual` when model suggestions are not useful. In the interactive
review UI, `x` records an intentionally empty burst list; `q` or `Esc` saves
completed progress and exits without marking the current file complete.

### 5. Analyze physical properties

```bash
python -m after.burst_analysis \
  --cal-dir /path/to/after_runs/calibrated \
  --output-dir /path/to/after_runs/analysis \
  --dm-range 5 \
  --dm-step 0.1 \
  --rm-min -1000 \
  --rm-max 1000
```

Measured quantities include TOA, peak flux, fluence, width, burst bandwidth,
SNR, DM, RM, linear/circular/total polarization, PA, and PAV. Write reruns with
different DM/RM ranges to separate output directories. `--cal-dir` is scanned
recursively, so it can point directly at the `<cal-root>` produced by batch
calibration.

Primary outputs:

```text
burst_results.csv
DM / RM / polarization diagnostic figures
```

To search a common RM directly from multiple labeled calibrated H5 files:

```bash
python -m after.burst_sync_rm \
  --cal-dir /path/to/after_runs/calibrated_df1 \
  --output-dir /path/to/after_runs/joint_rm \
  --rm-min -50000 \
  --rm-max 50000 \
  --test-window full:-50000:50000 \
  --test-window expected:30000:40000 \
  --n-null 1000
```

`after.burst_sync_rm` reports both the primary per-time-sample PA-independent
power sum (`time_pa_power`) and a fixed-weight stack of standardized per-burst
RM-versus-linear-degree curves (`linear_degree_stack`). It reads
`attrs["bursts"]`, selects the strongest time samples from Stokes I alone, and
uses the union of channel-level RFI masks. It never applies a time-frequency
pixel mask. The off-pulse trials use the same time-sample counts and channel
masks to include the look-elsewhere effect within each declared test window.
Both analysis paths derive the RM spacing automatically from the narrowest
RMSF implied by the selected effective lambda-squared coverage; users specify
only `--rm-min` and `--rm-max`.

### 6. Build the observation dashboard

```bash
python -m after.burst_dashboard \
  --csv /path/to/after_runs/analysis/burst_results.csv \
  --output /path/to/after_runs/analysis/burst_dashboard.html \
  --analysis-dir /path/to/after_runs/analysis \
  --source FRBNAME \
  --date YYYYMMDD \
  --reference-dm 539 \
  --rm-significance-threshold 5 \
  --top-n 10
```

The dashboard is a self-contained HTML report that can be opened locally or
printed to PDF.

## Data contracts

### Cut H5

```text
data: (nsamp, npol, nchan)
freq: (nchan,), MHz
attrs: start_sample, file_mjd, toa_sec, time_reso, npol, nchan,
       segment_length, obs_start_mjd, beam, dm
```

### Calibrated H5

```text
data:        (4, nsamp, nchan), Stokes I/Q/U/V, Jy
freq:        (nchan,), MHz
rfi_mask:    (nsamp, nchan), bool
rfi_channel: (nchan,), bool
gain:        (nchan,), K/Jy
gain_err:    (nchan,), K/Jy
attrs: time_reso_raw, time_reso, down_time, down_freq,
       dm, beam, ra, dec
```

### Accepted burst region

```json
{
  "time_start": 120,
  "time_end": 180,
  "freq_start": 40,
  "freq_end": 500,
  "confidence": 0.82
}
```

An intentionally rejected page is represented by an empty burst list rather
than a missing review record.

### Analysis CSV

Every DM and polarization measurement carries an explicit status:

```text
dm, dm_err, dm_status, dm_error_reason
rm, rm_err, ..., pol_status, pol_error_reason
```

Successful rows use status `ok` and an empty reason. Failed searches use status
`failed`, preserve the exception type/message, and store scientific outputs as
NaN. A failed fit is therefore never indistinguishable from a measured zero or
the nominal cut DM.

## Models and outputs

AFTER includes the default burst detector at
`models/best_model_yolo11n_ema.pth`. Select another compatible checkpoint with
`--model-path` when comparing or updating detectors.

Bundled binary assets are identified by content hash:

| Artifact | Verified contents and provenance | SHA-256 |
|---|---|---|
| `models/best_model_yolo11n_ema.pth` | YOLO11n-compatible `OrderedDict` state dict with 499 entries; loaded successfully on the validated `compute13` stack and introduced in repository commit `17511c1` on 2026-06-22. The checkpoint does not embed the training dataset, epoch, command, or Ultralytics version, so the hash is its authoritative version. | `9BEEF810651B7B4B793A0DD85DFBB0E0959406BAE4B8D322313C841791E830FA` |
| `highcal_20201014_psr_tny.npz` | 19-beam calibration table with `freq (4096,) float32` and `tcal (4096, 2, 19) float64`; introduced in the same commit. The generator/source version is not embedded, so the filename date and hash are the available provenance. | `4FC36ACC2E639962B2A10C7F81803FA88C93F4F85B33D07D657ABC40CD410F66` |

A complete run can produce:

- cut and calibrated H5 files;
- `detections.json` and burst review figures;
- `burst_results.csv` and DM/RM/polarization diagnostics;
- a self-contained `burst_dashboard.html`.

Keep each observation or parameter rerun in a dedicated output directory so
relabeling, DM/RM sweeps, and dashboard refreshes do not silently overwrite
earlier results.

## License

AFTER is released under the [MIT License](LICENSE).

## DRAFTS and AFTER

```text
DRAFTS: transient search and candidate selection
    -> confirmed source / date / beam / TOA / DM
AFTER: cut, calibrate, review, measure, and report
```

Use [DRAFTS](https://github.com/SukiYume/DRAFTS) when the task is to find
candidates in observation data. Use AFTER after the candidate list is known
and the goal is calibrated physical characterization.

---

<div align="center">
  <sub>AFTER · From confirmed FAST transients to calibrated measurements</sub>
</div>
