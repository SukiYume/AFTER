---
name: fast-frb-observation-processing
description: "Install, validate, or run AFTER, the post-search FAST FRB pipeline: TOA-guided cuts, flux and polarization calibration, burst detection with label review, flux/fluence and DM/RM/polarization measurements, common-RM searches, and observation dashboards. Use when the user wants to process FAST FRB data from raw FITS, cut H5, or calibrated H5, to rerun or recover a stage, to check AFTER products, or to get the commands for any of these steps."
---

# AFTER FAST FRB Observation Processing

Locate the complete AFTER checkout before running a stage; this skill can be installed separately. The sections below give the entry point, command template, and checks for each stage. The references hold the input-table formats, product contracts, rerun rules, and the common-RM procedure. The templates match the checkout that ships this skill. Literal values in them are working values, written out so that a recorded command documents the run; some differ from the CLI defaults (`--mode`, `--dm-range`, the RM bounds), and the text beside each template says so. If a checkout rejects an option, read that entry point's `--help`: the skill may come from another version.

Helper scripts for the mechanical steps sit in `scripts/` beside this file. `<skill-dir>` below is the folder that holds this file; run the scripts with the processing environment's Python. Only `drop_detection_keys.py` changes an existing file. `toa_plan.py` and `drop_detection_keys.py` need only the standard library, so they run with any Python.

`check_products.py` is the check of the cut, calibration, detection, and analysis stages. Run it once after the stage and again only when that stage's products change; a later stage relies on that result. Analysis stops by itself on a malformed label list, and the dashboard on an unfinished analysis, so those two conditions need no separate inspection. Detection and batch calibration exit with status 0 when they find nothing to process, so judge a stage by its check and not by the exit status.

```text
raw FAST FITS + TOA list -> cut H5 -> calibrated H5 -> detection
  -> accepted H5 burst labels -> measurements + CSV + analysis manifest
  -> optional observation dashboard
```

## 1. Scope and interaction

- Start from the earliest input that exists and continue through the product the user asked for, stopping where the user says. When only a command is requested, return the command and run nothing. Installation, validation, and command-only requests keep no run record.
- Find paths, metadata, environments, assets, and existing products yourself. TOAs and scientific settings come from the user or the observation records. Section 3 lists what a full run needs; put everything still missing into one message.
- TOAs and labels the user has accepted stay as they are. Pause at an outstanding review gate; when the review is complete, rerun that stage's check only if the review changed the products.
- Take the host, source, date, beam, environment, and every path from the current request, not from an earlier run or from the examples here.
- When the raw data are on another host, cut and calibrate there, from the checkout the user names; on that host `<skill-dir>` is `skills/fast-frb-observation-processing` inside the checkout. Then transfer the calibrated products to the place the user names, normally the user's own machine, and run detection, label review, and the later stages on that copy. If code has to be copied to the host, copy an explicit list of source files and leave the tables already there untouched.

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

Resolve `gain_para.csv`, `highcal_20201014_psr_tny.npz`, and `models/best_model_yolo11n_ema.pth` from that checkout. The code reads `gain_para.csv` from the repository root; the Tcal table and the model are passed as `--cal-npz` and `--model-path`. Before a stage starts, confirm that the files it needs exist, including any replacement the user supplies.

Activate the Python environment before running anything. On Windows, Conda activation or `conda run -n <environment> ...` supplies native-library paths.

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

For a full run from raw FITS, settle the following before the first command, and ask for everything still missing in one message:

- **Where to run:** host, checkout, Python environment, and a run root for the outputs.
- **Cut:** source, date, beam, raw path, TOAs with their zero point and reference frequency, DM, and segment length. Use an established segment length or confirm the script default.
- **Calibration:** RA/DEC, noise-diode period, and saved resolution (section 5 gives the default).
- **Detection:** `auto` or `semi-auto` for the first pass. Label review happens on the user's own machine unless the user says otherwise.
- **Analysis:** DM half-range and step, RM bounds; for a common-RM search also its RM bounds and test windows.
- **Hand-off:** where finished products go, when they are to be transferred.

When TBIN and the segment length are already known, run `toa_plan.py` (section 4) first, so that the groups of close signals the user has to check go into the same message.

Lay out one run so that each stage finds the previous one. Without a layout from the user, use one run root: `<run-root>/tables` for `<tables>`, `<run-root>/cut` for `<cut-root>`, `<run-root>/cal` for `<cal-root>`, and `<run-root>/detections` and `<run-root>/analysis` for the last two stages. The batch cutter writes to `<output-root>/<date>/` and the batch calibrator expects `<cut-root>/<FRB>/<date>/`, so give the cutter `--output-root <cut-root>/<FRB>`, or `--output-root <cut-root>` together with `--by-source`. Detection and analysis scan their `--cal-dir` recursively and accept one date directory or the whole `<cal-root>`. Every stage creates its own output directories. Use a separate output directory for each observation and for each parameter comparison.

`<tables>` in the templates is where the run keeps its event and source tables. Use the tables the user names; otherwise write new ones in `<run-root>/tables`. Catalogs already present in the checkout or on the host belong to the user: read them, and change them only on request.

Cutting and calibration skip outputs that already exist, and detection skips files already recorded in `detections.json`. Read the rerun reference before repeating a stage or using `--overwrite`.

Keep `processing_run.json` in the run root as the log and progress of an executed run, and continue the one that is already there when a run resumes. After each stage, and before a review pause, add what was run (the command, host, environment, and time), the state of the stage (done, paused for review, or failed with the reason), warnings, and the action that remains. Give the output directory of each stage so that a later session finds the products. Do not copy into it what the products record themselves: parameters, counts, and measurement states stay in `obs_info.json`, the H5 attributes, `detections.json`, and `analysis_manifest.json`.

Load supporting references when their conditions apply:

| Reference | Read when |
|---|---|
| [Data and result contracts](references/data-and-results.md) | **Event table** or **Source table** before writing or checking a table; **Product files** when a check reports a problem or a field has to be read by hand; the remaining sections when running or interpreting analysis. |
| [Reruns and recovery](references/reruns-and-recovery.md) | Existing outputs may be reused, parameters change, or a stage fails. |
| [Common-RM processing](references/common-rm.md) | The requested output includes a common-RM search from labeled H5. |
| [Installation and validation](references/installation.md) | The request is to install AFTER or this skill, or to validate an installation. |

## 4. Cut raw FITS

Put the confirmed TOAs in a text file, one per line, with the candidate or figure name after the value. Values the user states are confirmed. TOAs read from search figures are confirmed once the user has accepted the peak locations and candidate edits; request that review when it is outstanding.

Preflight the observation on the host that holds the raw data:

```bash
python <skill-dir>/scripts/check_raw.py <raw directory> --beam <n> --toa-list <toa-list>
```

The script lists the beam's science FITS by scan with their index ranges and reports a missing index or several scans without `--raw-prefix`. From the first and last headers it prints `TBIN`, `NSBLK`, `NCHAN`, `NPOL`, the frequency range, the start MJD, and the observation length, and it confirms that every listed TOA lies inside the observation. A directory that mixes observations needs `--raw-prefix` here, and `raw_prefix` with the index bounds in the event table. The cutter checks the indices itself only for rows with `raw_prefix`, assumes equal lengths for the files between the first and the last, and copies the `_0001.fits` of the selected sequence for calibration, so that file needs no separate lookup.

TOA seconds refer to the observation start and the highest-frequency dedispersion reference. Convert upstream TOAs explicitly when they use another zero point, reference frequency, or barycentric time. When the zero point or reference frequency of the supplied TOAs is not stated, ask for it before cutting: at high DM an infinite-frequency reference differs from the top of the band by more than a cut window.

Plan the cuts:

```bash
python <skill-dir>/scripts/toa_plan.py <toa-list> --tbin <TBIN in seconds> --segment-length <raw samples> --output <cut-list>
```

The script writes every TOA with **two decimal places**, rounding half up. TOAs within `0.01 s` of the previous one count as the same signal and are never separated. Signals whose full span is below `T_merge = 0.90 * segment_length * TBIN` form a group; at `49.152 us` and `4096` samples that is about `0.1812 s`. A group becomes one cut by default, centered on the midpoint of its earliest and latest TOA. For every original TOA the script prints how many samples lie before and after it inside its cut window.

Signals that fit into one window are cut together. Whether a group of several signals really fits is judged on the signals themselves, and that check belongs to the user: report each such group with its window positions and wait for the answer. The window of the planned length has to hold every signal of the group completely. When it would hold one signal and only part of another, rerun with `--split <group numbers>`: that group becomes two adjacent cuts that do not overlap, divided midway between the two signals that lie farthest apart. A row marked as outside its window cannot be cut as planned; raise it with the user.

`--output` writes one line per cut with its TOA and its start sample. These are the `time` and `start_sample` columns of the event table, and `-` stands for the default window centered on the TOA. Keep the printed table with the run as the mapping from every original candidate to its cut. Cuts planned this way never overlap. Cut sets made before this procedure can, so in those the same burst may appear in two files; report it when a review shows that.

Cut through the batch cutter and an event table; for one observation the table has one row per cut. When the plan contains a split, the table needs its header line with `start_sample` as the eighth column. The single-observation launcher is the alternative when the user asks for it: its settings are constants in a tracked source file, and it has no start-sample setting, so it cannot place a split cut.

Read **Event table** in the data-contract reference before writing or editing the table, then validate it:

```bash
python batch_processing/batch_cut_burst_data.py \
  --burst-txt <tables>/<FRB>_Burst.txt \
  --output-root <cut-root>/<FRB> \
  --save-frb-name <FRB> \
  --segment-length <raw samples> \
  --workers <n> \
  --dry-run
```

`--dry-run` resolves the row groups and raw file lists and writes nothing. It stops on a missing raw directory, on a beam without FITS or without its `_0001.fits`, and, for a row with `raw_prefix`, on a gap in that scan. It does not open the FITS headers and prints only the file count of each group. Compare the reported groups, file counts, and output directories with the file count from `check_raw.py` and the plan, then run the same command without it. Pass `--segment-length` explicitly; it applies to rows without their own `segment_length`, and the batch default is `65536` raw samples. For a table that holds several sources, use `--by-source` in place of `--save-frb-name`: each source goes to `<output-root>/<name>/<date>/` and its files take the `name` column. Repeat `--only-source` or `--only-date` to restrict the rows. `--workers` (default `8`) is the number of processes within a group, one per TOA. Each output date directory receives the cut H5 files, the first matching beam FITS, and `obs_info.json`.

For the single-observation launcher, set `DATA_PATH`, `SAVE_PATH`, `TOA_FILE` (one TOA in seconds per line: the first column of the cut list), `DM`, `SEGMENT_LENGTH` (default `4096`), `FRB_NAME`, `DATE`, `BEAM`, and `NUM_WORKERS` in `after/cut_burst_data.py`, then run `python cut_burst_data.py`. A driver script that imports the functions instead uses `read_obs_info`, `calc_dispersion_shift`, `cut_one_burst`, and `write_obs_info_json(output_dir, observations, source_name, observation_date)`; it has to write each date summary after all cut groups of that date finish and copy the matching calibration FITS itself.

After cutting, run `python <skill-dir>/scripts/check_products.py cut <cut-root>/<FRB>/<date>`. It checks every cut H5 against the cut contract, the file names, `obs_info.json`, and the calibration FITS, and it prints the recorded settings. Compare the DM, beam, and cut length with the request; NPOL, channel count, and time resolution come from the raw headers seen in the preflight. Compare the cut count with the number of rows in the cut list; the cutter prints a skip line for a TOA outside the observation and continues. A cut that starts before the observation has a negative `start_sample`, written as `n#########` in its file name; that is expected. The window positions the user checked in the plan settle the coverage of merged signals; the signals themselves are seen on the calibration quicklooks, so the cuts need no plotting of their own.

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

`--dm-file` is the source table; read **Source table** in the data-contract reference before writing one. Products go to `<cal-root>/<FRB>/<date>/`: one `*_cal.h5` and one quicklook `*.jpg` per cut. `--workers` (default `8`) runs one process per date-and-beam group. The batch calibrator has no date option: it takes every date directory under `<cut-root>/<FRB>` and skips the cuts that already have an output. Keep a `<cut-root>` of its own for the run, or the other dates there are calibrated with the same options.

Set the scientific options deliberately:

- **Noise period.** Take the **nominal noise-diode period in seconds** from the observation record or the user and pass it as `--noise-period-s`; `0.2 s` is only the script default. Folding needs at least two samples per cycle and one complete cycle in the calibration FITS, and it finds the On/Off phase and duty cycle itself. For function calls, pass the same `noise_period_s` to `fold_noise_cal` and `process_one_burst`. The calibration run writes the fold diagnostic that confirms the period. Run `python -m after.calibration_noise <date-dir>/<prefix>_0001.fits --noise-period-s <seconds> --output-dir <dir>` beforehand only when the period is unknown or a fold has failed.
- **Saved resolution.** With neither `--down-time` nor `--down-freq`, the saved factors are the plotting ones: the time factor is `round(8 * 49.152 us / TBIN)` and the frequency factor is `round(NCHAN / 512)`, each at least 1. Standard 49.152 us, 4096-channel data are therefore saved at `(8, 8)`, that is 0.393 ms and 512 channels. Check that against the requested measurement before accepting it. `--down-time 1` and `--down-freq 1` keep the raw resolution. `--time-crop-samples N` center-crops `N` raw samples before downsampling and then defaults the time factor to 1. `--target-time-reso-ms T --output-time-samples N` calibrates the full input, derives an integer time factor from each file's raw resolution, and keeps the central `N` samples. `--target-time-reso-ms` excludes `--down-time`, and `--output-time-samples` excludes `--time-crop-samples`. Choose `down_time=1` for raw-time peak-flux comparisons.
- **Channel width for RM.** Keep the saved frequency channels fine enough for the largest |RM| of the requested individual or common search. Across a channel of width `dnu` at frequency `nu`, the polarization angle turns by `x = 2 * RM * c^2 * dnu / nu^3` rad (RM in rad m^-2, `c` in m/s, `dnu` and `nu` in Hz), and the linear polarization is reduced by `sin(x) / x`. Evaluate it at the bottom of the band. When `sin(x) / x` falls below `0.9`, report the loss and propose a finer saved frequency resolution; below `0.5` the resolution cannot support the search. At the default 512 saved channels these two levels are reached near |RM| = 4500 and 10800 rad m^-2 at 1000 MHz. The code itself sets no limit.
- **RFI.** The FFT method is the default; `--no-rfi-fft` selects the entropy method.

For one directory, set `BURST_DIR`, `OUTPUT_DIR`, `CAL_NPZ`, `RA`, `DEC`, `DOWN_TIME`, `DOWN_FREQ`, `TIME_CROP_SAMPLES`, `TARGET_TIME_RESO` (seconds), `OUTPUT_TIME_SAMPLES`, `RFI_FFT`, `NOISE_PERIOD_S`, `OVERWRITE`, and `NUM_WORKERS` in `after/calibration.py`, then run `python calibration.py`.

Four-product data also write one six-panel noise-diode diagnostic PNG per calibration FITS. Inspect it once; it is the check of the noise period. Panels A and B should show a clean square wave with one On and one Off level, and panel C a phase and amplitude that stay stable across the time blocks. Two-product data use AA/BB and have no diagnostic plot.

After calibrating, run `python <skill-dir>/scripts/check_products.py cal <cal-root>/<FRB>/<date> --cut-dir <cut-root>/<FRB>/<date>`. It confirms that every cut has a `*_cal.h5` and quicklook, checks the datasets and attributes, and prints the recorded settings. NPOL, DM, and beam are carried over from the cuts; compare the values set at this stage with the request: coordinates, saved resolution and sample count, any cropping, noise period, RFI method, and calibration files. Look at the quicklooks of merged or closely spaced signals to confirm that each signal sits inside its window. Mark the stage partial while requested products are missing or failed, and follow the recovery reference. After remote completion, transfer the calibrated products and the run record to the agreed target; detection and the later stages continue on that copy.

## 6. Detect and accept labels

Use the requested detection mode. For an unattended first pass, set **`--mode auto`** explicitly because the CLI default, `semi-auto`, opens the review window:

```bash
python -m after.burst_detect \
  --mode auto \
  --cal-dir <cal-root>/<FRB>/<date> \
  --model-path models/best_model_yolo11n_ema.pth \
  --model-name yolo11n \
  --conf 0.25 \
  --max-horizontal-aspect 3.0 \
  --output-dir <detections>/<FRB>/<date>
```

Without `--output-dir`, detection writes to `<cal-dir>/detections`. `--conf` and `--max-horizontal-aspect` are written at their defaults, and detection-stage RFI uses the entropy method unless `--rfi-fft` is added. `semi-auto` shows each model proposal for acceptance or redrawing and `manual` skips the model. Both open a window. Label review is normally done on the user's own machine, not on the processing host. Detection writes its labels into the calibrated H5 files, so detection, the review, and the later stages all use the same transferred copy. When the user does the review, give the exact command to run.

Detection writes H5 `attrs["bursts"]`, detection RFI products, `detections.json`, and review plots under `plots/`. Run `python <skill-dir>/scripts/check_products.py det <cal-root>/<FRB>/<date> --det-dir <detections>/<FRB>/<date>` once after detection and once after each later label change. It verifies the H5 labels, their bounds, the aligned RFI products, and the agreement with `detections.json`, and it prints the label count of every file.

Then inspect the review plots. Record one line per H5 with its relative path, label count, review disposition (`accepted`, `accepted empty`, or `needs review`), and reason in `detection_review_manifest.txt` beside `detections.json`, or in the review record that already exists; the counts come from the check output. Flag missed, empty, low-confidence, overlapping, split, edge-clipped, misplaced, or implausible regions. Report files needing attention and pause for outstanding label acceptance.

To correct selected labels, remove only their entries from `detections.json`:

```bash
python <skill-dir>/scripts/drop_detection_keys.py <detections>/<FRB>/<date>/detections.json <key> ...
```

Each key is an H5 path relative to `--cal-dir`. A part of the file name is enough when it matches one key only, and the file stays unchanged unless every argument matches exactly one key. To find the file of a given TOA, read `bursts` in the cut directory's `obs_info.json`, which pairs each cut file with its `toa_sec`; the calibrated file adds `_cal` to that name. Then rerun the detection command with `--mode semi-auto` and otherwise the same options. Every mode skips the files already recorded in `detections.json`, so only the removed entries come up for review, and a reviewed file gets its H5 labels overwritten. To label every file by hand, give `--mode manual` its own output directory.

In the review window, Enter or closing the window accepts the boxes shown, left-drag draws a box and the first drag discards the model boxes, right-click undoes the latest manual box, and `x` accepts an intentionally empty list. `q` or Esc saves completed progress and leaves the current file pending.

Record accepted empty lists as completed reviews. The H5 label list is authoritative for analysis; recover missing attributes before continuing. When all intended files have accepted empty lists, proceed to the zero-result analysis record.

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

Without `--output-dir`, analysis writes to `<cal-dir>/analysis`. Set `--rm-min` and `--rm-max` for the science case, because the defaults span ±50000 rad m^-2. The output directory receives `burst_results.csv`, `analysis_manifest.json`, and one diagnostic subdirectory per H5. Apply the data-contract reference for units, resolution, RFI masks, time/frequency gates, and interpretation of each measurement status.

`--dm-range` is a half-range around each H5 cut DM; the template uses `5`, and the CLI default is `10`. RM spacing is derived from effective lambda-squared coverage and RMSF width. Analysis runs at the saved resolution unless `--target-down-time` or `--target-down-freq` is given; these factors are relative to the raw input and must be integer multiples of the saved ones. Analysis stops when a target factor would empty an accepted region. When the frequency factor is used, evaluate the channel-width criterion of section 5 for the RM range at the resulting channel width.

After analysis, run `python <skill-dir>/scripts/check_products.py analysis <analysis>/<FRB>/<date> --cal-dir <cal-root>/<FRB>/<date>`. It checks the completion state, the row and measurement-state counts against the CSV, and whether files or labels changed after the analysis, and it prints the recorded parameters. Compare them with the request and review the intentional empty files. Look at the diagnostic plots of every detection you report and of every row with a failed or invalid state. An all-empty accepted label set produces a header-only CSV and `status="no_bursts"`; record it as a completed candidate-review result.

A requested common-RM search runs `after.burst_sync_rm` on the labeled H5 files and does not need the analysis output; follow the common-RM reference.

## 8. Summarize and hand off

Build a requested dashboard from the current CSV. The dashboard reads the manifest beside `burst_results.csv` and stops unless the analysis completed, so the manifest needs no separate look. For a dashboard-only request on results that this run has not checked, run the analysis check of section 7 once first.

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

Give the source, the observation date as `YYYYMMDD`, and the reference DM of the analyzed observation; `--analysis-dir` supplies the diagnostic plots for the gallery. Open the HTML once and confirm that the plots are embedded and that the counts and states agree with the output of the analysis check.

For executed or paused processing runs, report source/date/beam, repository and environment, completed stages, product paths, review status, counts, measurement states, warnings, and run-record locations. For a review pause, include the review record, exact correction command, and remaining action. Resume at the paused stage and complete the requested stages.
