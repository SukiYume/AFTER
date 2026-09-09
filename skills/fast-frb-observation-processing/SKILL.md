---
name: fast-frb-observation-processing
description: "Install, validate, or run AFTER for post-search FAST FRB processing: TOA-guided cuts, calibration, reviewed labels, flux/fluence and DM/RM/polarization measurements, common-RM searches, and observation summaries."
---

# AFTER FAST FRB Observation Processing

Locate the complete AFTER checkout before running a stage; this skill can be installed separately. Read the selected repository's relevant `README.md` section for each active stage, including its commands, CLI examples, and public schemas. Use the instructions below to select stages, validate inputs and outputs, manage review, and recover interrupted work.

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

Resolve `gain_para.csv`, `highcal_20201014_psr_tny.npz`, and `models/best_model_yolo11n_ema.pth` from that checkout. Verify the assets required by the active stage, including user-supplied replacements.

Activate the selected Python environment before validation. On Windows, Conda activation or `conda run -n <environment> ...` supplies native-library paths.

Inspect the stage source to establish its entry-point type before invoking `--help`. Detection, analysis, common RM, dashboard, and batch wrappers provide argparse CLIs. The direct cut/calibration launchers use source constants; inspect those constants before execution. Run `python -m after.<module>` from the repository root, or use the supported root launchers `cut_burst_data.py` and `calibration.py`. Choose `batch_processing/` for a batch catalog or requested batch workflow.

For installation, clone `https://github.com/SukiYume/AFTER.git` if needed, follow **Installation** and **Validate the installation** in the README, and persist `DATA_PROCESSING_ROOT`. Copy the complete skill folder when skill installation is requested. Validation-only work uses the existing checkout and environment.

Verify the installed `SKILL.md`, `agents/openai.yaml`, and linked references. Run an available skill validator, using `PYTHONUTF8=1` on Windows when needed. If the host lacks that validator, check YAML metadata, reference resolution, and README runtime checks, then report that validation scope.

Read the installed skill directly during the installation task; a new Codex task discovers it, and a restarted app or CLI receives newly persisted environment variables.

## 3. Choose a starting stage and record the run

| Available input | Required information | Next stage |
|---|---|---|
| Raw FITS | Source/date/beam, raw path, TOAs, cut DM, segment length in raw samples, cut output | Cut |
| Cut H5 | Matching same-beam calibration FITS, nominal noise period, Tcal file, RA/DEC, saved resolution, output | Calibrate |
| Calibrated H5 | Original NPOL, saved resolution, detection mode, model when used, output | Detect/review |
| Accepted H5 labels | Acceptance status, DM settings, RM settings for four-product data, analysis output | Analyze |
| Current result CSV | Matching analysis manifest when available, dashboard metadata/output | Summarize |

For a full raw-data run, also collect the downstream calibration, analysis, and transfer settings. Read metadata and configured scripts first; use an established segment length or confirm the applicable script default before cutting.

Maintain `processing_run.json` in the observation's output directory for executed processing runs. Reuse an existing equivalent run record. Record inputs, source/date/beam, host, source revision or digest, environment, commands, parameters, products, file/region counts, warnings, stage status, and review status. Update the record after each executed stage and before a review pause; use module-generated provenance as evidence.

Load supporting references when their conditions apply:

| Reference | Read when |
|---|---|
| [Data and result contracts](references/data-and-results.md) | Validating calibration inputs/products or running and interpreting analysis. |
| [Reruns and recovery](references/reruns-and-recovery.md) | Existing outputs may be reused, labels need correction, parameters change, or a stage fails. |
| [Common-RM processing](references/common-rm.md) | The requested output includes a common-RM search from labeled H5. |

## 4. Cut raw FITS

Preflight the selected observation:

- Build the sorted beam-matched FITS list and check sequence continuity and timing. The cutter assumes a continuous logical sequence with equal nominal intermediate file lengths. Resolve missing files, gaps, or mixed observations before use.
- Read `TBIN`, `NSBLK`, `NCHAN`, `NPOL`, the frequency axis, and observation start. TOA seconds refer to that start and the highest-frequency dedispersion reference. Convert upstream coordinates explicitly when needed.
- Locate the matching `_0001.fits` for calibration and verify its beam and observation.

For TOAs obtained from search figures:

1. Write cut-ready TOAs with **two decimal places** and map every original candidate/figure to its rounded TOA and eventual cut.
2. Use the user's accepted peak locations and candidate edits. Request review of the actual signal peaks when that acceptance is outstanding.
3. Calculate `T_cut = segment_length * TBIN` and `T_merge = 0.90 * T_cut` in seconds. At `49.152 us` and `4096` samples they are `0.201326592 s` and approximately `0.1812 s`. Recompute for each sampling interval and cut length.
4. Sort confirmed TOAs and report close groups whose full span is below `T_merge`. Check the full span of a chain of neighboring candidates.
5. For each accepted merge, write the midpoint to two decimals. Check the actual sample window around the rounded midpoint against every original signal, its visible width, and background margins. Use separate cuts or an accepted longer segment when coverage fails.
6. Preserve the original-to-final mapping when rounded TOAs share a cut. Record merges and final distinct cut centers.

Configure `DATA_PATH`, `SAVE_PATH`, `TOA_FILE`, `DM`, `SEGMENT_LENGTH`, `FRB_NAME`, `DATE`, `BEAM`, and worker count in `after/cut_burst_data.py`, then run its module or root launcher. A named configured remote script receives its supported inputs directly. An imported workflow can use `read_obs_info`, `calc_dispersion_shift`, `cut_one_burst`, and `save_obs_json(output_dir, observations, source_name, observation_date)`. Supply complete scan records and write each date summary after all its cut groups finish; include the matching calibration FITS in the output.

Compare output counts with final distinct, in-range cut centers. Check shapes, DM, effective cut duration, timing metadata, `cut_signature`, and `obs_info.json`. Preserve negative `start_sample` and the `n#########` filename token. Inspect cuts around merged signals to verify coverage.

## 5. Calibrate

Use the README's direct or batch entry point with the selected beam, RA/DEC, calibration FITS/Tcal, output, saved resolution, RFI mode, cropping, and worker count. Establish original NPOL and the **nominal noise-diode period in seconds** from the observation. `0.2 s` is the script default; verify that it matches the observation. For function calls, pass the same `noise_period_s` to `fold_noise_cal` and `process_one_burst`.

Inspect the folded On/Off diagnostic where available. Four-product data provide the full diagnostic; two-product data use AA/BB and skip the cross-hand diagnostic. Choose `down_time=1` for raw-time peak-flux comparisons and sufficiently fine frequency channels for the requested individual or common RM range. Apply the detailed field, unit, and NPOL checks in the data-contract reference.

Verify each successful cut has a current `*_cal.h5` and quicklook. Compare recorded calibration inputs, signature, resolution, cropping, and noise period with the requested settings. Mark the stage partial while requested products are missing or failed, and follow the recovery reference. After remote completion, transfer the requested calibrated products and run records to the agreed target.

## 6. Detect and accept labels

Use the requested detection mode. For an unattended first pass, set **`--mode auto`** explicitly because the CLI default is interactive. Set the run's `--cal-dir`, model when used, and `--output-dir` using the README command.

Detection writes H5 `attrs["bursts"]`, detection RFI products, `detections.json`, and review plots. Inspect the plots and metadata, then record relative paths, label counts, review dispositions, and reasons in `detection_review_manifest.txt` or the existing equivalent review record. Flag missed, empty, low-confidence, overlapping, split, edge-clipped, misplaced, or implausible regions. Report files needing attention and pause for outstanding label acceptance.

For selected corrections, follow **Targeted label correction** in the rerun reference, preserving the same detection configuration. Record accepted empty lists as completed reviews. After acceptance, verify H5 labels, bounds, aligned RFI products, and counts. The H5 label list is authoritative for analysis; recover missing attributes before continuing. When all intended files have accepted empty lists, proceed to the zero-result analysis record.

## 7. Analyze and interpret

Use the README analysis command with confirmed DM settings, RM settings appropriate to original NPOL, and an explicit output directory. Record the chosen bounds and measurement scope. Apply the data-contract reference for units, resolution, RFI masks, time/frequency gates, and interpretation of each measurement status.

`--dm-range` is a half-range around each H5 cut DM. RM spacing is derived from effective lambda-squared coverage and RMSF width. Analysis target downsampling factors are relative to the raw input and must be integer multiples of the saved factors. Check that the resulting arrays preserve each accepted region and the required RM resolution.

Verify `burst_results.csv` against `analysis_manifest.json`: completion state, CSV hash, current inputs and parameters, accepted regions, intentional empty files, row counts, and measurement-state counts. Inspect diagnostics for valid measurements and reported failures. An all-empty accepted label set produces a header-only CSV and `status="no_bursts"`; record it as a completed candidate-review result.

For a requested common-RM search, follow the common-RM reference and run `after.burst_sync_rm` directly from labeled H5. That mode takes its measurement input from H5 labels and calibrated data.

## 8. Summarize and hand off

Build a requested dashboard from the validated current CSV using the README command and `--analysis-dir` for diagnostic assets. Check the matching manifest, then verify that the HTML opens and its counts, states, and embedded plots match the run. A dashboard-only request uses the existing validated measurements.

For executed or paused processing runs, report source/date/beam, repository and environment, completed stages, product paths, review status, counts, measurement states, warnings, and run-record locations. For a review pause, include the review record, exact correction command, and remaining action. Resume by verifying the accepted products and completing the requested stages.
