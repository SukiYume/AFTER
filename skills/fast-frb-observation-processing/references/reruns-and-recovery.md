# Reruns and recovery

Use this reference when repeating a stage, changing parameters, or recovering from a failure.

## Downstream rebuild scope

Use a separate output directory for parameter comparisons. For an in-place rerun (only on explicit target paths), rebuild every downstream stage affected:

| What changed | Required rebuild |
|---|---|
| Raw input, TOAs, cut DM, or `segment_length` | Cut -> Calibrate -> Detect/Review -> Analyze -> Dashboard |
| Coordinates, beam, cal assets, noise period, RFI, saved resolution/crop | Calibrate -> Detect/Review -> Analyze -> Dashboard |
| Detection model, confidence, or detection RFI | Detect/Review -> Analyze -> Dashboard |
| Accepted H5 labels | `check_products.py det` -> Analyze -> Dashboard |
| Analysis DM/RM bounds, resolution, or time/freq gates | Analyze (new dir or rerun) -> Dashboard |
| Dashboard presentation options | Dashboard only |

## Skip and overwrite behavior

- **Cutting & calibration** skip existing output files without comparing parameters. Pass `--overwrite` to rebuild in place (`OVERWRITE = True` in `after/calibration.py`; single-obs cutter has no overwrite flag—remove target `.h5` files).
- **Caution with `batch_cut_burst_data.py --overwrite`**: it clears all existing H5 files matching `<FRB>-<output_date>-M<beam>-*.h5` before rebuilding selected rows, which can delete cuts outside the current TOA subset. Confirm the clearing scope first, or delete only the specific cut files.
- **Detection** skips every file whose relative-path key is already in `detections.json`. After recalibration (which wipes `attrs["bursts"]`), either use a new detection output directory or drop the affected keys with `scripts/drop_detection_keys.py`.
- **Analysis** invalidates the old `burst_results.csv` on start and rewrites CSV + manifest, leaving stale per-burst plots if regions were removed; prefer a fresh analysis directory when labels change.

## Common recovery cases

- **Calibration noise-cal fold fails:** verify `--noise-period-s` (`0.1`, `0.2`, `0.4`, `1`, `2` s), inspect the diagnostic PNG, or run `python -m after.calibration_noise <cal_fits> --noise-period-s <seconds> --output-dir <dir>` standalone. Batch calibration automatically tries sibling same-date segments (`YYYYMMDD_1`, `YYYYMMDD_2`) for the same beam on `ValueError`.
- **RM boundary peak:** verify saved frequency channel width supports the wider RM range, then rerun analysis with expanded `--rm-min`/`--rm-max` in a separate output directory.
- **Unexpected raw-time peak flux:** recalibrate into a separate directory with `--down-time 1`, then detect/review and analyze.
- **Single-burst rerun:** place only the target `*_cal.h5` in an isolated directory (or symlink/copy) and analyze into a separate output directory.
- **Analysis failed (`status="failed"`):** inspect `analysis_manifest.json` for the recorded error, fix the upstream issue (commonly missing or out-of-bounds `attrs["bursts"]`), and rerun.
