# Reruns and recovery

Read this reference when prior outputs exist, a stage must be repeated, or the user requests a changed DM, calibration, resolution, model, label set, or range.

## Reuse and authorization

Identify the requested run and resolve its absolute output paths before overwrite or cleanup. Existing authorization for that target and operation remains sufficient. Use a separate output directory for a scientific comparison or alternate parameter set. For an authorized in-place rerun, verify upstream identity and all dependent products within the requested scope.

| Change | Required downstream action |
|---|---|
| Raw input, TOA/cut center, cut DM or segment length | Re-cut, calibrate, detect/review, analyze and rebuild requested summaries. |
| Coordinates/beam, calibration assets, noise period, RFI, saved resolution/crop | Recalibrate, detect/review, analyze and rebuild requested summaries. |
| Model, confidence or detection RFI | Run detection with the intended settings, review its current labels, then analyze and summarize. |
| Accepted labels | Verify current H5 labels and aligned detection RFI, rerun analysis, then summarize. |
| Analysis DM/RM bounds, time/frequency selection or resolution | Run analysis in the chosen directory and rebuild its summary. |
| Dashboard presentation | Validate current results and regenerate the dashboard. |

Cutting and calibration skip a product whose output file already exists and do not compare it with the current inputs or settings. After a change listed in the table, rerun the affected stage in a separate output directory, or in place with `--overwrite` for the batch entry points and `OVERWRITE = True` for the single-directory calibration constants. The single-observation cutter has no overwrite switch; remove the cut H5 files it should rebuild.

Recalibration clears previous labels when it regenerates calibrated H5. Detection skips every file whose relative-path key is already in `detections.json`, regardless of model, settings, or code changes; files without a key are processed. After recalibration, remove the affected keys or use a new detection output directory so that detection processes the regenerated files. Preserve reviewed products in a separate run for a new model/configuration comparison.

Start analysis with current-format H5 files after validating labels, original NPOL, saved resolution, and data contracts. Analysis rewrites the CSV and manifest of its output directory and leaves the plots of regions that no longer exist, so use a new analysis directory after labels change. Keep any explicitly requested metadata migration separate from ordinary processing.

For a subset of cut files, delete those H5 files and rerun, or use a separate output directory. The batch cutter's `--overwrite` option clears every matching source/date/beam H5 before rebuilding selected rows; that scope can include cuts outside the requested TOAs. Verify the complete clearing scope before invoking it.

## Targeted label correction

For a subset of incorrect auto labels, remove only their entries from `detections.json` with `python <skill-dir>/scripts/drop_detection_keys.py <detections>/<FRB>/<date>/detections.json <key> ...`. Each key is an H5 path relative to `--cal-dir`; a part of the file name is enough when it matches one key only, and the file stays unchanged unless every argument matches exactly one key. To find the file of a given TOA, read `bursts` in the cut directory's `obs_info.json`, which pairs each cut file with its `toa_sec`; the calibrated file adds `_cal` to that name. Then rerun the detection command with `--mode semi-auto` and the same `--cal-dir`, `--output-dir`, `--model-path`, `--model-name`, `--conf`, `--max-horizontal-aspect`, and `--rfi-fft` settings. Every mode skips the files already recorded in the `detections.json` of its output directory, so the removed entries receive review and the others stay. To label every file by hand, give `--mode manual` its own output directory. A reviewed file gets its H5 labels overwritten.

In the UI, Enter accepts the boxes shown, left-drag draws a box and the first drag discards the model boxes, right-click undoes the latest manual box, and `x` accepts an intentionally empty list. `q` or Esc saves completed progress and leaves the current file pending.

After review, run `python <skill-dir>/scripts/check_products.py det <cal-root>/<FRB>/<date> --det-dir <detections>/<FRB>/<date>` to verify `attrs["bursts"]`, index bounds, `burst_rfi_mask`, `burst_rfi_channel`, and `burst_rfi_method`, then record review counts. Treat each accepted empty list as a completed review outcome.

## Recovery cases

- **Missing labels after recalibration:** run detection on the new products. Verify the new H5 labels and RFI before analysis.
- **Unexpected raw-time peak flux:** choose a separate calibrated output with `down_time=1`, then detect/review and analyze the resulting products.
- **Wrong cut duration:** confirm the intended raw sample count, verify cleanup authorization and resolved targets, then rebuild only the affected chain.
- **Calibration fold fails:** verify the nominal period, selected beam/date FITS, cycle coverage, and On/Off diagnostic. Batch fallback handles folding validation failures using same-date, same-beam segments. A missing calibration FITS in the input date directory stops batch preparation. Record the actual selected file or failure.
- **Effective burst band or background is empty:** retain the invalid state, inspect labels/RFI/data coverage, and correct the relevant upstream stage.
- **Every reviewed label list is empty:** run analysis once to produce the current header-only CSV and `no_bursts` manifest, then complete the run record.
- **Missing H5 label attribute:** recover the intended accepted labels or run detection/review, then verify the recovered product.
- **RM boundary peak:** verify frequency resolution and then use a justified expanded range in a separate analysis directory.
- **Single-burst rerun:** use an isolated cal-dir copy/view containing the selected H5 and a separate analysis directory; record its source product.
- **Analysis failure:** inspect `analysis_manifest.json` and the recorded error. The dashboard requires a successful analysis state.

Update `processing_run.json` with the failed or completed stage, exact commands, current output paths, scientific state, and remaining review action.
