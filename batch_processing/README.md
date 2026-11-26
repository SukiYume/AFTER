# AFTER Batch Processing

[简体中文](README.zh-CN.md)

`batch_processing/` provides two entry points: one cuts confirmed events, the other calibrates cut H5 for detection and measurement.

All commands below assume that the current directory is the AFTER repository root. See the [main README](../README.md) for installation and the complete scientific workflow.

## Choose an entry point

| Task | Entry point | Use when |
|---|---|---|
| Cut a `*_Burst.txt` catalog | `batch_cut_burst_data.py` | Standard rows use a common window; named columns preserve per-row windows and raw scans; `--by-source` handles a catalog that holds several sources. |
| Calibrate cut H5 files in batches | `batch_calibration.py` | Produce Stokes I/Q/U/V, RFI masks, and `*_cal.h5`. |

Inspect the full CLI before running a batch:

```bash
python batch_processing/batch_cut_burst_data.py --help
python batch_processing/batch_calibration.py --help
```

## 1. Cut a standard event catalog

### Input table

`batch_cut_burst_data.py` reads a whitespace-separated `*_Burst.txt`. A header is optional and may be written as a comment line (`# base project ...`); each data row must contain at least seven columns:

```text
base project name date beam dm time
```

Copy [`Burst.example.txt`](Burst.example.txt) as a header-only starting point.

| Column | Meaning |
|---|---|
| `base` | First component of the raw-data root, without the leading `/`. |
| `project` | Project directory. |
| `name` | Raw-observation source directory. |
| `date` | Observation date directory, normally `YYYYMMDD`. |
| `beam` | FAST beam number; for example, `1` selects `M01`. |
| `dm` | DM used for cut boundaries and metadata. |
| `time` | Confirmed TOA in seconds from the start of the selected raw scan. |

The raw directory is resolved as:

```text
/<base>/<project>/<name>/<date>/
```

`time` comes from the observer or an upstream search product. Its zero point is the start of the selected raw scan. The path convention targets POSIX observation archives.

The header names any additional columns after the first seven: `segment_length`, `output_date`, `raw_prefix`, `raw_first_index`, `raw_last_index`, `start_sample`, `raw_start_mjd`, `output_start_mjd`, and `raw_access`. A per-row `segment_length` takes priority over the CLI default. `output_date` supports `YYYYMMDD` and `YYYYMMDD_N`. `raw_prefix` selects one scan, and the index bounds select a continuous numeric FITS sequence. Plain, `.xz`, `.gz`, and `.bz2` FITS are supported; a plain copy takes priority when both forms exist. The copied calibration `_0001.fits` is decompressed.

`start_sample` preserves the exact window start when a displayed TOA has been rounded. The TOA must lie inside this window. `raw_start_mjd` checks the selected scan start within 1 ms. `raw_access` records verified read access for the processing operator. Additional provenance columns are retained in the table and ignored by the cutter.

`output_start_mjd` sets a shared output time origin for merged scans. Output filenames and `start_sample` use this origin; `file_mjd` preserves the physical sample time. The JSON `observations` records each raw scan's true start; the raw sample index follows from the origin difference and the H5 `start_sample`. This supports the merged same-date FRB20201124A layout.

`--dry-run` validates the table groups and raw file lists without writing outputs.

### Run

```bash
python batch_processing/batch_cut_burst_data.py \
  --burst-txt /path/to/catalogs/FRBXXXX_Burst.txt \
  --output-root /path/to/after_runs/cut/FRBXXXX \
  --save-frb-name FRBXXXX \
  --segment-length 65536 \
  --workers 8
```

`--segment-length` is the fallback number of samples in each cut and defaults to `65536`. The wrapper groups rows by raw path, date, beam, DM, scan selection, output date, and window length; copies the first matching beam FITS needed for calibration; and calls the `after.cut_burst_data` helpers for every TOA.

Typical output:

```text
<output-root>/
  <date>/
    *_0001.fits
    *.h5
    obs_info.json
```

A cut whose H5 already exists is skipped. `--overwrite` clears each selected source/output-date/beam once before rebuilding all its groups and refreshes the copied calibration FITS. This clearing scope includes existing cuts beyond the selected TOAs.

`obs_info.json` summarizes all cut H5 in the date directory, including per-burst metadata and observation exposure. Its fields are described in the [observation summary contract](../README.md#observation-summary).

### Catalogs with several sources

When one catalog holds several sources, add `--by-source`. Each source is written to `<output-root>/<name>/<date>/`, and its files are named after the `name` column. `--only-source` and `--only-date` restrict the rows that are processed; both can be repeated. Check the groups with `--dry-run` first:

```bash
python batch_processing/batch_cut_burst_data.py \
  --burst-txt /path/to/catalogs/Selected_LongPeriod_Burst.txt \
  --output-root /path/to/after_runs/long_period_cut \
  --by-source \
  --only-source FRBXXXX \
  --only-date YYYYMMDD \
  --workers 8 \
  --dry-run
```

## 2. Batch flux and polarization calibration

### Input layout

```text
<root-dir>/
  <FRB>/
    <date>/
      *.h5
      *_0001.fits
```

The source table is whitespace separated:

```text
FRB_name DM RA DEC
```

RA and DEC may use colon notation or another Astropy-readable unit format. The table DM provides source metadata; calibration reads each cut H5's own DM. Every beam requires a matching `Mxx..._0001.fits` in its input date directory; a missing file stops batch preparation.

Optional `date_start date_end` columns give inclusive `YYYYMMDD` bounds; `-` leaves a boundary open. A seventh column, `target_time_reso_ms`, records the saved time resolution. One source can have several epoch rows. Same-date rows with different DMs are selected using each cut H5's DM; overlapping rows with the same DM are rejected. Split output dates use their first eight digits. Explicit `--down-time`, `--target-time-reso-ms`, or `--time-crop-samples` settings take priority over the table resolution. The required `--dm-file` argument selects the source table for each run. Observation input tables are maintained outside the release.

For split same-day directories such as `YYYYMMDD_1` and `YYYYMMDD_2`, a noise-folding validation failure triggers a search through other segments of the same date and beam. If every candidate fails validation, processing stops for that group. The file that was used is recorded in the H5 attribute `cal_fits`.

`NPOL=2` uses AA/BB for flux calibration and skips the diagnostic requiring cross-hands. `NPOL=4` supports the full noise-diode diagnostic and polarization calibration.

The noise-diode period is explicit: the default is `--noise-period-s 0.2`. Pass the nominal observation setting, for example `0.1`, `0.4`, `1`, or `2`. Folding requires at least two samples per cycle and at least one complete cycle in the calibration FITS. Only the total period is supplied; the folded profile automatically determines the On/Off phase, duration, and duty cycle. The nominal value is recorded in the H5 attribute `noise_period_s`.

### Run

```bash
python batch_processing/batch_calibration.py \
  --root-dir /path/to/after_runs/cut \
  --cal-root /path/to/after_runs/calibrated \
  --dm-file /path/to/catalogs/h5_calibration_dm_file.txt \
  --cal-npz highcal_20201014_psr_tny.npz \
  --noise-period-s 0.2 \
  --workers 8
```

Limit processing to selected sources:

```bash
python batch_processing/batch_calibration.py \
  --root-dir /path/to/after_runs/cut \
  --cal-root /path/to/after_runs/calibrated \
  --dm-file /path/to/catalogs/h5_calibration_dm_file.txt \
  --cal-npz highcal_20201014_psr_tny.npz \
  --only FRBXXXX FRBYYYY \
  --workers 8
```

Saved-resolution choices:

- omit `--down-time` and `--down-freq` for automatic, plot-friendly values;
- use `--down-time 1` to retain the raw time resolution;
- use `--down-freq 1` to retain the raw frequency channels;
- use `--time-crop-samples 512` to center-crop 512 raw time samples before downsampling; unless explicitly overridden, time downsampling becomes 1 and the JPG is redrawn directly at the saved resolution.
- use `--target-time-reso-ms 0.786432 --output-time-samples 512` to calibrate the complete input first, choose a separate integer time-downsampling factor for each raw resolution, and only then center-crop the downsampled result to 512 samples. `--target-time-reso-ms` cannot be combined with `--down-time`, and `--output-time-samples` cannot be combined with `--time-crop-samples`.

FFT RFI detection is enabled by default. Pass `--no-rfi-fft` to use entropy mode instead.

Output layout:

```text
<cal-root>/<FRB>/<date>/
  *_cal.h5
  *.jpg
```

An existing `*_cal.h5` is skipped, and `--overwrite` recalibrates it. The [calibrated H5 contract](../README.md#calibrated-h5) lists the stored attributes and describes what a recalibrated file needs afterwards. Use a separate `--cal-root` when comparing calibration or downsampling settings.

## Hand off to detection and analysis

Continue with **Detect and review burst regions** and **Analyze physical properties** in the [main README](../README.md#quick-start). Both entry points recursively discover `*_cal.h5`, so `--cal-dir` can be the batch `<cal-root>`. Review or correct the proposed regions written to H5 `attrs["bursts"]` before measuring flux, fluence, DM, RM, and polarization.
