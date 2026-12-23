# Reruns and Recovery

## What to Rebuild

A change reaches every later stage, so rebuild from the first one it affects:

| What changed | Rebuild from |
|---|---|
| Raw input, TOAs, cut DM, or segment length | Cut |
| Coordinates, beam, calibration assets, noise period, RFI method, saved resolution or crop | Calibrate |
| Detection model, confidence, or detection RFI | Detect |
| Accepted labels, DM or RM bounds, analysis resolution, or time and frequency gates | Analyze |
| Dashboard options | Dashboard |

## Skipping and Overwriting

- **Cutting and calibration** skip existing outputs without comparing settings. `--overwrite` rebuilds in place. For cuts it first deletes `<FRB>-<output_date>-M<beam>-*.h5`, including cuts outside the current event table, and `obs_info.json`; for calibration it clears the reviewed labels in `attrs["bursts"]`. To rebuild a few cuts, remove only their files. The single-observation calibrator has `OVERWRITE = True` in `after/calibration.py`, and the single-observation cutter has no such setting.
- **Detection** skips every file whose key is in `detections.json`. After a recalibration, use a new detection directory or drop the affected keys with `scripts/drop_detection_keys.py`.
- **Analysis** resets `burst_results.csv` when it starts and leaves the plots of removed regions behind. Use a fresh analysis directory when labels change.

## Recovery

- **The noise-diode fold fails:** try the period the observation was set to (`0.1`, `0.2`, `0.4`, `1`, or `2` s) and look at the diagnostic plot; `python -m after.calibration_noise <cal_fits> --noise-period-s <seconds> --output-dir <dir>` folds one file alone. Batch calibration already tries the same beam in sibling segments of the date (`YYYYMMDD_1`, `YYYYMMDD_2`).
- **The RM peak sits on a boundary:** check that the saved channel width supports a wider range, then analyze again with wider `--rm-min` and `--rm-max` in a new directory.
- **The peak flux is needed at raw time resolution:** calibrate into a new directory with `--down-time 1`, then detect, review, and analyze.
- **One burst file needs a rerun:** copy or link only its `*_cal.h5` into a separate directory and analyze it into a separate output directory.
- **Analysis ends with `status="failed"`:** `analysis_manifest.json` records the error, commonly a missing or out-of-bounds `attrs["bursts"]`; fix the cause upstream and rerun.
