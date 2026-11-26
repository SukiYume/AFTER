# Reruns and recovery

Read this reference when prior outputs exist, a stage must be repeated, or the user requests a changed DM, calibration, resolution, model, label set, or range.

## Reuse and authorization

Identify the requested run and resolve its absolute output paths before overwrite or cleanup. Existing authorization for that target and operation remains sufficient. Use a separate output directory for a scientific comparison or alternate parameter set. For an authorized in-place rerun, rebuild every dependent product that the table lists for the change.

| Change | Required downstream action |
|---|---|
| Raw input, TOA/cut center, cut DM or segment length | Re-cut, calibrate, detect/review, analyze and rebuild requested summaries. |
| Coordinates/beam, calibration assets, noise period, RFI, saved resolution/crop | Recalibrate, detect/review, analyze and rebuild requested summaries. |
| Model, confidence or detection RFI | Run detection with the intended settings, review its current labels, then analyze and summarize. |
| Accepted labels | Run the detection check of `SKILL.md` section 6, rerun analysis, then summarize. |
| Analysis DM/RM bounds, time/frequency selection or resolution | Run analysis in the chosen directory and rebuild its summary. |
| Dashboard presentation | Regenerate the dashboard. |

Cutting and calibration skip a product whose output file already exists and do not compare it with the current inputs or settings. After a change listed in the table, rerun the affected stage in a separate output directory, or in place with `--overwrite` for the batch entry points and `OVERWRITE = True` for the single-directory calibration constants. The single-observation cutter has no overwrite switch; remove the cut H5 files it should rebuild.

Recalibration clears previous labels when it regenerates calibrated H5. Detection skips every file whose relative-path key is already in `detections.json`, regardless of model, settings, or code changes; files without a key are processed. After recalibration, remove the affected keys or use a new detection output directory so that detection processes the regenerated files. Preserve reviewed products in a separate run for a new model/configuration comparison.

Analysis starts from the files that passed the detection check; they need no further validation. Analysis rewrites the CSV and manifest of its output directory and leaves the plots of regions that no longer exist, so use a new analysis directory after labels change. Keep any explicitly requested metadata migration separate from ordinary processing.

For a subset of cut files, delete those H5 files and rerun, or use a separate output directory. The batch cutter's `--overwrite` option clears every matching source/date/beam H5 before rebuilding selected rows; that scope can include cuts outside the requested TOAs. Verify the complete clearing scope before invoking it.

## Recovery cases

- **Missing labels after recalibration:** run detection on the new products and continue from section 6 of `SKILL.md`.
- **Unexpected raw-time peak flux:** choose a separate calibrated output with `down_time=1`, then detect/review and analyze the resulting products.
- **Wrong cut duration:** confirm the intended raw sample count, verify cleanup authorization and resolved targets, then rebuild only the affected chain.
- **Calibration fold fails:** verify the nominal period, selected beam/date FITS, cycle coverage, and On/Off diagnostic. Batch fallback handles folding validation failures using same-date, same-beam segments. A missing calibration FITS in the input date directory stops batch preparation. Record the actual selected file or failure.
- **Effective burst band or background is empty:** retain the invalid state, inspect labels/RFI/data coverage, and correct the relevant upstream stage.
- **Every reviewed label list is empty:** run analysis once to produce the current header-only CSV and `no_bursts` manifest, then complete the run record.
- **Missing H5 label attribute:** recover the intended accepted labels or run detection/review, then run the detection check of section 6.
- **RM boundary peak:** verify frequency resolution and then use a justified expanded range in a separate analysis directory.
- **Single-burst rerun:** use an isolated cal-dir copy/view containing the selected H5 and a separate analysis directory; record its source product.
- **Analysis failure:** inspect `analysis_manifest.json` and the recorded error. The dashboard requires a successful analysis state.

Update `processing_run.json` with the failed or completed stage, the exact commands, and the action that remains.
