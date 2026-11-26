---
name: fast-frb-observation-processing
description: "Install, validate, or run AFTER, the post-search FAST FRB pipeline: TOA-guided cuts, flux and polarization calibration, burst detection with label review, flux/fluence and DM/RM/polarization measurements, common-RM searches, and observation dashboards. Use when the user wants to process FAST FRB data from raw FITS, cut H5, or calibrated H5, to rerun or recover a stage, to check AFTER products, or to get the commands for any of these steps."
---

# AFTER FAST FRB Observation Processing

Locate the complete AFTER checkout before running a stage; this skill can be installed separately. The sections below give the entry point, command template, and checks for each stage. The references hold the input-table formats, product contracts, rerun rules, and the common-RM procedure. The templates match the checkout that ships this skill. Literal values in them are the defaults, written out so that a recorded command documents the run. If a checkout rejects an option, read that entry point's `--help`: the skill may come from another version. The repository `README.md` covers installation and background for human readers.

Helper scripts for the mechanical steps sit in `scripts/` beside this file. `<skill-dir>` below is the folder that holds this file; run the scripts with the processing environment's Python. Only `drop_detection_keys.py` changes an existing file.

```text
raw FAST FITS + TOA list -> cut H5 -> calibrated H5 -> detection
  -> accepted H5 burst labels -> measurements + CSV + analysis manifest
  -> optional observation dashboard
```

## 1. Scope and interaction

- Continue from the earliest valid input through the requested final product. Honor command-only, review-only, selected-mode, and user-specified stopping points.
- Discover paths, metadata, environments, assets, and existing products locally. Obtain confirmed TOAs and scientific settings from the user or authoritative observation records; collect remaining blocking inputs in one message.
- Preserve user choices and prior acceptance of the specific TOAs and labels. Pause at an outstanding review gate, then verify the edited products when review is complete.
- Treat host, source/date/beam, environment, and every input/output path as per-run values. Use the user's named remote script root and transfer targets; apply an explicit source-file allowlist for an authorized deployment so local catalogs remain intact.
- Return a requested command directly. Create helper files when execution requires them. Create or update processing records while executing or resuming observation processing; installation, validation-only, and command-only requests use their requested deliverable.

## 2. Locate the repository and environment

Select the explicitly supplied repository first, then `DATA_PROCESSING_ROOT`, then a working directory containing these sentinels:

```text
after/cut_burst_data.py
after/calibration.py
after/burst_detect.py
after/burst_analysis.py
after/rfi.py
after/zenith_angle.py
calibration.py
cut_burst_data.py
gain_para.csv
```

Resolve `gain_para.csv`, `highcal_20201014_psr_tny.npz`, and `models/best_model_yolo11n_ema.pth` from that checkout. The code reads `gain_para.csv` from the repository root; the Tcal table and the model are passed as `--cal-npz` and `--model-path`. Verify the assets required by the active stage, including user-supplied replacements.

Activate the selected Python environment before validation. On Windows, Conda activation or `conda run -n <environment> ...` supplies native-library paths.

There are two kinds of entry point. Detection, analysis, common RM, the dashboard, and the two batch scripts (`batch_processing/batch_cut_burst_data.py` and `batch_processing/batch_calibration.py`) are argparse CLIs. The single-observation launchers `cut_burst_data.py` and `calibration.py` take their settings from constants in `after/cut_burst_data.py` and `after/calibration.py`. They have no argument parser, so `--help` would start a run with the current constants; inspect the constants before execution. Run every command from the repository root.

When the request is to install AFTER or this skill, or to validate an installation, follow [Installation and validation](references/installation.md).

## 3. Choose a starting stage and record the run

| Available input | Required information | Next stage |
|---|---|---|
| Raw FITS | Source/date/beam, raw path, TOAs, cut DM, segment length in raw samples, cut output | Cut |
| Cut H5 | Matching same-beam calibration FITS, nominal noise period, Tcal file (`--cal-npz`), RA/DEC, saved resolution, output | Calibrate |
| Calibrated H5 | Original NPOL, saved resolution, detection mode, model when used, output | Detect/review |
| Accepted H5 labels | Acceptance status, DM settings, RM settings for four-product data, analysis output | Analyze |
| Current result CSV | Matching analysis manifest when available, dashboard metadata/output | Summarize |

For a full raw-data run, also collect the downstream calibration, analysis, and transfer settings. Read metadata and configured scripts first; use an established segment length or confirm the applicable script default before cutting.

Lay out one run so that each stage finds the previous one. The batch cutter writes to `<output-root>/<date>/` and the batch calibrator expects `<cut-root>/<FRB>/<date>/`, so give the cutter `--output-root <cut-root>/<FRB>`, or `--output-root <cut-root>` together with `--by-source`. Detection and analysis scan their `--cal-dir` recursively and accept one date directory or the whole `<cal-root>`. Every stage creates its own output directories. Use a separate output directory for each observation and for each parameter comparison.

`<tables>` in the templates is where the run keeps its event and source tables. Use the tables the user names; otherwise write new ones beside the run outputs. Catalogs already present in the checkout or on the host belong to the user: read them, and change them only on request.

Cutting and calibration skip outputs that already exist, and detection skips files already recorded in `detections.json`. Read the rerun reference before repeating a stage or using `--overwrite`.

Maintain `processing_run.json` in the observation's output directory for executed processing runs. Reuse an existing equivalent run record. Record inputs, source/date/beam, host, source revision or digest, environment, commands, parameters, products, file/region counts, warnings, stage status, and review status. Update the record after each executed stage and before a review pause; use module-generated provenance as evidence.

Load supporting references when their conditions apply:

| Reference | Read when |
|---|---|
| [Data and result contracts](references/data-and-results.md) | **Event table** or **Source table** before writing or checking a table; **Product files** when validating the outputs of a stage; the remaining sections when running or interpreting analysis. |
| [Reruns and recovery](references/reruns-and-recovery.md) | Existing outputs may be reused, a review pause or label correction needs its command, parameters change, or a stage fails. |
| [Common-RM processing](references/common-rm.md) | The requested output includes a common-RM search from labeled H5. |
| [Installation and validation](references/installation.md) | The request is to install AFTER or this skill, or to validate an installation. |

## 4. Cut raw FITS

Preflight the selected observation:

- Build the sorted beam-matched FITS list and check sequence continuity and timing. The cutter assumes a continuous logical sequence with equal nominal intermediate file lengths. Resolve missing files, gaps, or mixed observations before use.
- Read `TBIN`, `NSBLK`, `NCHAN`, `NPOL`, the frequency axis, and observation start from the FITS headers. TOA seconds refer to that start and the highest-frequency dedispersion reference. Convert upstream TOAs explicitly when they use another zero point, reference frequency, or barycentric time. When the zero point or reference frequency of the supplied TOAs is not stated, ask for it before cutting: at high DM an infinite-frequency reference differs from the top of the band by more than a cut window.
- Locate the matching `_0001.fits` for calibration and verify its beam and observation.

For TOAs obtained from search figures:

1. Use the user's accepted peak locations and candidate edits. Request review of the actual signal peaks when that acceptance is outstanding.
2. Put the confirmed TOAs in a text file, one per line with the candidate or figure name after the value, and run:

   ```bash
   python <skill-dir>/scripts/toa_plan.py <toa-list> --tbin <TBIN in seconds> --segment-length <raw samples>
   ```

   The script writes every TOA with **two decimal places**, rounding half up, groups the TOAs whose full span is below `T_merge = 0.90 * segment_length * TBIN`, and prints how many samples lie before and after each original TOA inside its cut window. At `49.152 us` and `4096` samples, `T_merge` is about `0.1812 s`.
3. Report the close groups. For each merge the user accepts, rerun with `--merge <group numbers>` (for example `--merge 1 3`), or with `--merge` alone to merge every group; the cut center becomes the midpoint of the earliest and latest TOA of the group, to two decimals. Every cut window is centered on its cut center, so close TOAs that stay separate give overlapping cuts that each contain both signals. Check the printed window positions against every original signal, its visible width, and background margins. Use separate cuts or an accepted longer segment when coverage fails.
4. Add `--output <file>` to write the final distinct cut centers, one value in seconds per line. These are the `time` values of the event table, or the `TOA_FILE` of the single-observation cutter. Keep the printed table with the run as the mapping from every original candidate to its cut.

Select the entry point from the input. An event table (`*_Burst.txt`), or a request for the batch workflow, runs through the batch cutter. Otherwise one observation with a plain TOA list can run through the constants in the entry block of `after/cut_burst_data.py`.

For an event table, read **Event table** in the data-contract reference before writing or editing one, then validate it:

```bash
python batch_processing/batch_cut_burst_data.py \
  --burst-txt <tables>/<FRB>_Burst.txt \
  --output-root <cut-root>/<FRB> \
  --save-frb-name <FRB> \
  --segment-length <raw samples> \
  --workers <n> \
  --dry-run
```

`--dry-run` resolves the row groups and raw file lists and writes nothing. It stops on a missing raw directory, a beam without FITS, or a gap in a selected scan, and it does not open the FITS headers. Compare the reported groups, file counts, and output directories with the plan, then run the same command without it. Pass `--segment-length` explicitly; it applies to rows without their own `segment_length`, and the batch default is `65536` raw samples. For a table that holds several sources, use `--by-source` in place of `--save-frb-name`: each source goes to `<output-root>/<name>/<date>/` and its files take the `name` column. Repeat `--only-source` or `--only-date` to restrict the rows. `--workers` (default `8`) is the number of processes within a group, one per TOA. Each output date directory receives the cut H5 files, the first matching beam FITS, and `obs_info.json`.

For one observation, set `DATA_PATH`, `SAVE_PATH`, `TOA_FILE` (one TOA in seconds per line), `DM`, `SEGMENT_LENGTH` (default `4096`), `FRB_NAME`, `DATE`, `BEAM`, and `NUM_WORKERS` in `after/cut_burst_data.py`, then run `python cut_burst_data.py`. A named configured remote script receives its supported inputs directly. An imported workflow can use `read_obs_info`, `calc_dispersion_shift`, `cut_one_burst`, and `write_obs_info_json(output_dir, observations, source_name, observation_date)`. Supply complete scan records and write each date summary after all its cut groups finish; include the matching calibration FITS in the output.

After cutting, run `python <skill-dir>/scripts/check_products.py cut <cut-root>/<FRB>/<date>`. It checks every cut H5 against the cut contract, the file names, `obs_info.json`, and the calibration FITS, and it prints the recorded DM, cut length, and time resolution; compare those with the request. Compare the cut count with the final distinct, in-range cut centers; the cutter prints a skip line for a TOA outside the observation and continues. Preserve negative `start_sample` and the `n#########` filename token. Inspect cuts around merged signals to verify coverage.

## 5. Calibrate

Use the batch entry point when the cuts follow the `<cut-root>/<FRB>/<date>/` layout, each date directory holding the cut H5 files and the same-beam `*_0001.fits`:

```bash
python batch_processing/batch_calibration.py \
  --root-dir <cut-root> \
  --cal-root <cal-root> \
  --dm-file <tables>/h5_calibration_dm_file.txt \
  --cal-npz highcal_20201014_psr_tny.npz \
  --noise-period-s <seconds> \
  --only <FRB> \
  --workers <n>
```

`--dm-file` is the source table; read **Source table** in the data-contract reference before writing one. Products go to `<cal-root>/<FRB>/<date>/`: one `*_cal.h5` and one quicklook `*.jpg` per cut. `--workers` (default `8`) runs one process per date-and-beam group.

Set the scientific options deliberately:

- **Noise period.** Establish original NPOL and the **nominal noise-diode period in seconds** from the observation and pass it as `--noise-period-s`. `0.2 s` is the script default; verify that it matches the observation. Folding needs at least two samples per cycle and one complete cycle in the calibration FITS, and it finds the On/Off phase and duty cycle itself. For function calls, pass the same `noise_period_s` to `fold_noise_cal` and `process_one_burst`. To test a period before calibrating, run `python -m after.calibration_noise <date-dir>/<prefix>_0001.fits --noise-period-s <seconds> --output-dir <dir>`.
- **Saved resolution.** With neither `--down-time` nor `--down-freq`, the saved factors follow the plot-friendly ones; resolve the actual factors from the raw resolution and the requested measurement before accepting them. `--down-time 1` and `--down-freq 1` keep the raw resolution. `--time-crop-samples N` center-crops `N` raw samples before downsampling and then defaults the time factor to 1. `--target-time-reso-ms T --output-time-samples N` calibrates the full input, derives an integer time factor from each file's raw resolution, and keeps the central `N` samples. `--target-time-reso-ms` excludes `--down-time`, and `--output-time-samples` excludes `--time-crop-samples`. Choose `down_time=1` for raw-time peak-flux comparisons, and keep the frequency channels fine enough for the largest |RM| of the requested individual or common search: across a channel of width `dnu` at frequency `nu`, the polarization angle turns by `x = 2 * RM * c^2 * dnu / nu^3` rad, and the linear polarization is reduced by `sin(x) / x`. Evaluate it at the bottom of the band.
- **RFI.** The FFT method is the default; `--no-rfi-fft` selects the entropy method.

For one directory, set `BURST_DIR`, `OUTPUT_DIR`, `CAL_NPZ`, `RA`, `DEC`, `DOWN_TIME`, `DOWN_FREQ`, `TIME_CROP_SAMPLES`, `TARGET_TIME_RESO` (seconds), `OUTPUT_TIME_SAMPLES`, `RFI_FFT`, `NOISE_PERIOD_S`, `OVERWRITE`, and `NUM_WORKERS` in `after/calibration.py`, then run `python calibration.py`.

Four-product data also write one noise-diode diagnostic PNG per calibration FITS; inspect its folded On/Off profile. Two-product data use AA/BB and have no diagnostic plot. Apply the detailed field, unit, and NPOL checks in the data-contract reference.

After calibrating, run `python <skill-dir>/scripts/check_products.py cal <cal-root>/<FRB>/<date> --cut-dir <cut-root>/<FRB>/<date>`. It confirms that every cut has a `*_cal.h5` and quicklook, checks the datasets and attributes, and prints the recorded resolution, noise period, RFI method, and calibration files. Compare those values and any cropping with the requested settings. Mark the stage partial while requested products are missing or failed, and follow the recovery reference. After remote completion, transfer the requested calibrated products and run records to the agreed target.

## 6. Detect and accept labels

Use the requested detection mode. For an unattended first pass, set **`--mode auto`** explicitly because the CLI default, `semi-auto`, opens the review window:

```bash
python -m after.burst_detect \
  --mode auto \
  --cal-dir <cal-root>/<FRB>/<date> \
  --model-path models/best_model_yolo11n_ema.pth \
  --model-name yolo11n \
  --output-dir <detections>/<FRB>/<date>
```

Without `--output-dir`, detection writes to `<cal-dir>/detections`. `semi-auto` shows each model proposal for acceptance or redrawing and `manual` skips the model; both need a display.

Detection writes H5 `attrs["bursts"]`, detection RFI products, `detections.json`, and review plots under `plots/`. Inspect the plots and metadata, then record one line per H5 with its relative path, label count, review disposition, and reason in `detection_review_manifest.txt` or the existing equivalent review record. Flag missed, empty, low-confidence, overlapping, split, edge-clipped, misplaced, or implausible regions. Report files needing attention and pause for outstanding label acceptance.

For selected corrections, follow **Targeted label correction** in the rerun reference, preserving the same detection configuration. Record accepted empty lists as completed reviews. After detection, and again after every label change, run `python <skill-dir>/scripts/check_products.py det <cal-root>/<FRB>/<date> --det-dir <detections>/<FRB>/<date>` to verify the H5 labels, their bounds, the aligned RFI products, and the agreement with `detections.json`, and compare its counts with the review record. The H5 label list is authoritative for analysis; recover missing attributes before continuing. When all intended files have accepted empty lists, proceed to the zero-result analysis record.

## 7. Analyze and interpret

Run analysis with confirmed DM settings, RM settings appropriate to original NPOL, and an explicit output directory:

```bash
python -m after.burst_analysis \
  --cal-dir <cal-root>/<FRB>/<date> \
  --output-dir <analysis>/<FRB>/<date> \
  --dm-range 5 \
  --dm-step 0.1 \
  --rm-min -1000 \
  --rm-max 1000 \
  --seed 42
```

Without `--output-dir`, analysis writes to `<cal-dir>/analysis`. Set `--rm-min` and `--rm-max` for the science case, because the defaults span ±50000 rad m^-2. The output directory receives `burst_results.csv`, `analysis_manifest.json`, and one diagnostic subdirectory per H5. Record the chosen bounds and measurement scope. Apply the data-contract reference for units, resolution, RFI masks, time/frequency gates, and interpretation of each measurement status.

`--dm-range` is a half-range around each H5 cut DM. RM spacing is derived from effective lambda-squared coverage and RMSF width. Analysis runs at the saved resolution unless `--target-down-time` or `--target-down-freq` is given; these factors are relative to the raw input and must be integer multiples of the saved ones. When they are used, check that the resulting arrays preserve each accepted region and the channel width needed for the RM range.

After analysis, run `python <skill-dir>/scripts/check_products.py analysis <analysis>/<FRB>/<date> --cal-dir <cal-root>/<FRB>/<date>`. It checks the completion state, the row and measurement-state counts against the CSV, and whether files or labels changed after the analysis. Compare the recorded parameters with the request and review the intentional empty files. Inspect diagnostics for valid measurements and reported failures. An all-empty accepted label set produces a header-only CSV and `status="no_bursts"`; record it as a completed candidate-review result.

For a requested common-RM search, follow the common-RM reference and run `after.burst_sync_rm` directly from labeled H5. That mode takes its measurement input from H5 labels and calibrated data.

## 8. Summarize and hand off

Build a requested dashboard from the validated current CSV:

```bash
python -m after.burst_dashboard \
  --csv <analysis>/<FRB>/<date>/burst_results.csv \
  --output <analysis>/<FRB>/<date>/burst_dashboard.html \
  --analysis-dir <analysis>/<FRB>/<date> \
  --source <FRB> \
  --date <date> \
  --reference-dm <DM> \
  --rm-significance-threshold 5 \
  --top-n 10
```

Give the source, the observation date as `YYYYMMDD`, and the reference DM of the analyzed observation; `--analysis-dir` supplies the diagnostic plots for the gallery. Check the matching manifest, then verify that the HTML opens and its counts, states, and embedded plots match the run. A dashboard-only request uses the existing validated measurements.

For executed or paused processing runs, report source/date/beam, repository and environment, completed stages, product paths, review status, counts, measurement states, warnings, and run-record locations. For a review pause, include the review record, exact correction command, and remaining action. Resume by verifying the accepted products and completing the requested stages.
