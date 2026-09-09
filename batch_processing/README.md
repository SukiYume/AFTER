# AFTER Batch Processing

[简体中文](README.zh-CN.md)

`batch_processing/` provides five entry points for cutting confirmed events, rebuilding or converting legacy FITS, and calibrating cut H5 for detection and measurement.

All commands below assume that the current directory is the AFTER repository root. See the [main README](../README.md) for installation and the complete scientific workflow.

## Choose an entry point

| Task | Entry point | Use when |
|---|---|---|
| Cut a `*_Burst.txt` catalog | `batch_cut_burst_data.py` | Standard rows use a common window; named columns preserve per-row windows and raw scans. |
| Cut long-period or variable-window candidates | `batch_cut_selected_long_period.py` | Each row specifies its own `segment_length`; source/date filtering is useful. |
| Rebuild legacy burst FITS | `cut_burst_fits.py` | A checked rebuild catalog and the raw observation provide the inputs for reconstruction. |
| Convert legacy burst FITS to the current H5 schema | `fits_to_h5.py` | Existing cut FITS supply the burst data for conversion. |
| Calibrate cut H5 files in batches | `batch_calibration.py` | Produce Stokes I/Q/U/V, RFI masks, and `*_cal.h5`. |

Inspect the full CLI before running a batch:

```bash
python batch_processing/batch_cut_burst_data.py --help
python batch_processing/batch_cut_selected_long_period.py --help
python batch_processing/cut_burst_fits.py --help
python batch_processing/fits_to_h5.py --help
python batch_processing/batch_calibration.py --help
```

## 1. Cut a standard event catalog

### Input table

`batch_cut_burst_data.py` reads a whitespace-separated `*_Burst.txt`. A header is optional; each data row must contain at least seven columns:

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

A header can name additional columns after the first seven: `segment_length`, `output_date`, `raw_prefix`, `raw_first_index`, `raw_last_index`, `start_sample`, `raw_start_mjd`, `output_start_mjd`, and `raw_access`. A per-row `segment_length` takes priority over the CLI default. `output_date` supports `YYYYMMDD` and `YYYYMMDD_N`. `raw_prefix` selects one scan, and the index bounds select a continuous numeric FITS sequence. Plain, `.xz`, `.gz`, and `.bz2` FITS are supported; a plain copy takes priority when both forms exist. The copied calibration `_0001.fits` is decompressed.

`start_sample` preserves the exact window start when a displayed TOA has been rounded. The TOA must lie inside this window. `raw_start_mjd` checks the selected scan start within 1 ms. `raw_access` records verified read access for the processing operator. Additional provenance columns are retained in the table and ignored by the cutter.

`output_start_mjd` sets a shared output time origin for merged scans. Output filenames and `start_sample` use this origin; `file_mjd` preserves the physical sample time. The JSON `observations` records each raw scan's true start; the raw sample index follows from the origin difference and the H5 `start_sample`. This supports the merged same-date FRB20201124A layout.

The consolidated login01 inputs live under `/path/to/workspace/`: one `<FRB>_Burst.txt` per source and one `h5_calibration_dm_file.txt`. These tables record the selected raw scan and exact window for each entry. `--dry-run` validates the table groups and raw file lists without writing outputs.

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

Matching cuts are reused after checking `cut_signature`; changed source data or cut settings trigger regeneration. `--overwrite` clears each selected source/output-date/beam once before rebuilding all its groups and refreshes the copied calibration FITS. This clearing scope includes existing cuts beyond the selected TOAs.

`obs_info.json` summarizes all cut H5 in the date directory, including per-burst metadata and observation exposure. Its fields are described in the [observation summary contract](../README.md#observation-summary).

## 2. Cut candidates with per-row window lengths

`batch_cut_selected_long_period.py` is intended for candidates whose cut windows differ. Its minimal table extends the standard seven columns with `segment_length`:

```text
base project name date beam dm time segment_length [selected_images] [note]
```

`selected_images` and `note` are optional provenance fields and do not change the cut calculation. The parser also accepts the older extended layout that contains extra time-range columns.

Start with a dry run:

```bash
python batch_processing/batch_cut_selected_long_period.py \
  --plan-txt /path/to/catalogs/Selected_LongPeriod_Burst.txt \
  --output-root /path/to/after_runs/long_period_cut \
  --workers 8 \
  --dry-run
```

Remove `--dry-run` after checking the paths and groups. Source and date filters can be repeated:

```bash
python batch_processing/batch_cut_selected_long_period.py \
  --plan-txt /path/to/catalogs/Selected_LongPeriod_Burst.txt \
  --output-root /path/to/after_runs/long_period_cut \
  --only-source FRBXXXX \
  --only-date YYYYMMDD \
  --workers 8
```

Output layout:

```text
<output-root>/<source>/<date>/
  *_0001.fits
  *.h5
  obs_info.json
```

Matching cuts use the same `cut_signature` reuse check as standard batch cutting. `--overwrite` first clears matching H5 files for each selected source/date/beam, including cuts outside the selected TOAs, then rebuilds the requested rows. Verify the selected groups with `--dry-run` before using this option.

## 3. Rebuild or convert legacy burst FITS

If old cut FITS were removed after their exact reconstruction metadata was saved, `cut_burst_fits.py` can recreate them from the raw observation. Start with `--dry-run`; this validates the catalog, frozen raw-file order, and availability of uncompressed FITS without writing burst data:

```bash
python batch_processing/cut_burst_fits.py \
  --burst-txt /path/to/catalogs/FRBXXXX_legacy_fits_rebuild.txt \
  --raw-root /path/to/raw-root \
  --output-root /path/to/rebuilt-fits \
  --dry-run
```

Remove `--dry-run` only after checking every reported directory and group. Rows whose `rebuild_status` is not `ready*` stop the run by default; use `--skip-blocked` only after reviewing why those rows cannot be reconstructed exactly. The script writes only dedispersed burst FITS and does no calibration.

Use `fits_to_h5.py` to convert existing legacy cut FITS to the current H5 schema. The expected input resembles:

```text
<legacy-root>/
  <FRB>/
    <date>/
      *_0001.fits
      <FRB>-<date>-Mxx-<fits-number>-<start-sample>.fits
```

Place the matching `<FRB>_Burst.txt` catalogs under `--catalog-dir`. The normal input uses the same seven-column format described above. The legacy six-column `name beam project dm date time` format is also accepted. Date directory and filename tokens may be either `YYYYMMDD` or split forms such as `YYYYMMDD_1`. The converter matches catalog metadata using the source directory, date, beam, FITS number, and start sample.

```bash
python batch_processing/fits_to_h5.py \
  --observations-root /path/to/observation_metadata \
  --asd-root /path/to/legacy_burst_data \
  --output-root /path/to/after_runs/cut \
  --catalog-dir /path/to/catalogs \
  --workers 16
```

Limit the conversion to named sources:

```bash
python batch_processing/fits_to_h5.py \
  --observations-root /path/to/observation_metadata \
  --asd-root /path/to/legacy_burst_data \
  --output-root /path/to/after_runs/cut \
  --catalog-dir /path/to/catalogs \
  --only FRBXXXX FRBYYYY
```

The converter copies `_0001.fits` calibration files, writes current-schema cut H5 files, and creates `obs_info.json` in each output date directory. Use `--dry-run` for a read-only scope check, and use `--overwrite` to replace existing converted products. The required `--asd-root` explicitly selects the FITS tree. `--observations-root` supplies current-format `<source>/<date>/obs_info.json` scan records. Conversion requires a matching row in the seven-column cut catalog and reads its TOA and DM directly.

## 4. Batch flux and polarization calibration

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

For split same-day directories such as `YYYYMMDD_1` and `YYYYMMDD_2`, a noise-folding validation failure triggers a search through other segments of the same date and beam. If every candidate fails validation, processing stops for that group. The selected file is recorded in each H5's `calibration_inputs`.

`NPOL=2` uses AA/BB for flux calibration and skips the diagnostic requiring cross-hands. `NPOL=4` supports the full noise-diode diagnostic and polarization calibration.

The noise-diode period is explicit: the default is `--noise-period-s 0.2`. Pass the nominal observation setting, for example `0.1`, `0.4`, `1`, or `2`. Folding requires at least two samples per cycle and at least one complete cycle in the calibration FITS. Only the total period is supplied; the folded profile automatically determines the On/Off phase, duration, and duty cycle. The selected nominal value is recorded in H5 `calibration_inputs.noise_period_s`.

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

Each H5 stores its beam in `beam` and its input files, noise-diode period, and processing settings in `calibration_inputs`. The [calibrated H5 contract](../README.md#calibrated-h5) defines the reuse signature and label invalidation rules. Use a separate `--cal-root` when comparing calibration or downsampling settings.

## Hand off to detection and analysis

Continue with **Detect and review burst regions** and **Analyze physical properties** in the [main README](../README.md#quick-start). Both entry points recursively discover `*_cal.h5`, so `--cal-dir` can be the batch `<cal-root>`. Review or correct the proposed regions written to H5 `attrs["bursts"]` before measuring flux, fluence, DM, RM, and polarization.
