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

Current cut reuse checks its input/parameter/source signature. Raw FITS identity includes resolved file names, sizes and modification times; preserve source immutability when using that lightweight identity. Source H5, model, and analysis CSV records also use content hashes. Calibration signatures include the actual folded-noise and selected Tcal arrays, so repeated burst calibration can verify calibration content without repeatedly hashing multi-GB FITS.

Recalibration clears previous labels when it regenerates calibrated H5. Detection reuse requires the H5 content hash, label list, RFI shapes, model/configuration identity, record version, and review plot to match. Running detection with changed inputs/settings or incomplete legacy records initiates reprocessing. Preserve reviewed products in a separate run for a new model/configuration comparison.

For accepted legacy H5, start at analysis after validating labels, original NPOL, saved resolution, and data contracts. Follow the data-contract procedure to supply a verified lowercase `npol` in an isolated input copy when legacy metadata requires repair. Record the provenance limitations. Entering detection with legacy resume records initiates a fresh labeling pass.

For a subset of cut files, use signature-based per-file regeneration or a separate output directory. The standard and long-period batch cutters' `--overwrite` option clears every matching source/date/beam H5 before rebuilding selected rows; that scope can include cuts outside the requested TOAs. Verify the complete clearing scope before invoking it.

## Targeted label correction

For a subset of incorrect auto labels, remove only their relative-path keys from `detections.json`. Run semi-auto with the same `--cal-dir`, `--output-dir`, checkpoint/model, confidence, and RFI settings. Matching current records resume; removed or invalid entries receive review. Manual mode can use a dedicated output directory.

In the UI, Enter accepts, left-drag draws, right-click undoes the latest manual box, and `x` accepts an intentionally empty list. `q` or Esc saves completed progress and leaves the current file pending.

After review, verify `attrs["bursts"]`, index bounds, `burst_rfi_mask`, `burst_rfi_channel`, and `burst_rfi_method`, then record review counts. Treat each accepted empty list as a completed review outcome.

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
- **Analysis failure:** inspect `analysis_manifest.json` and the recorded error. The dashboard requires a successful current analysis state and matching CSV.

Update `processing_run.json` with the failed or completed stage, exact commands, current output paths, scientific state, and remaining review action.
