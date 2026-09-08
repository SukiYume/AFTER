# AFTER Batch Processing

[简体中文](README.zh-CN.md)

`batch_processing/` provides five entry points for cutting confirmed events, rebuilding or converting legacy FITS, and calibrating cut H5 for detection and measurement.

All commands below assume that the current directory is the AFTER repository root. See the [main README](../README.md) for installation and the complete scientific workflow.

## Choose an entry point

| Task | Entry point | Use when |
|---|---|---|
| Cut a standard `*_Burst.txt` catalog | `batch_cut_burst_data.py` | Every selected event uses the same `segment_length`. |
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
| `time` | Confirmed TOA in seconds from the start of the complete observation. |

The raw directory is resolved as:

```text
/<base>/<project>/<name>/<date>/
```

`time` comes from the observer or an upstream search product and uses the start of the complete observation as its zero point. The path convention targets POSIX observation archives.

### Run

```bash
python batch_processing/batch_cut_burst_data.py \
  --burst-txt /path/to/catalogs/FRBXXXX_Burst.txt \
  --output-root /path/to/after_runs/cut/FRBXXXX \
  --save-frb-name FRBXXXX \
  --segment-length 65536 \
  --workers 8
```

`--segment-length` is the number of samples in each cut and defaults to `65536`. The wrapper groups rows by raw path, date, beam, and DM; copies the first matching beam FITS needed for calibration; and calls the `after.cut_burst_data` helpers for every TOA.

Typical output:

```text
<output-root>/
  <date>/
    *_0001.fits
    *.h5
    obs_info.json
```

Matching cuts are reused after checking `cut_signature`; changed source data or cut settings trigger regeneration. `--overwrite` clears matching source/date/beam H5 files before each group is rebuilt and refreshes the copied calibration FITS. This clearing scope includes existing cuts beyond the TOAs in that group.

`obs_info.json` summarizes all cut H5 in the date directory, including per-burst metadata and observation exposure. Its fields and handling of mixed values are described in the [observation summary contract](../README.md#observation-summary).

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
  --asd-root /path/to/legacy_burst_data \
  --output-root /path/to/after_runs/cut \
  --catalog-dir /path/to/catalogs \
  --workers 16
```

Limit the conversion to named sources:

```bash
python batch_processing/fits_to_h5.py \
  --asd-root /path/to/legacy_burst_data \
  --output-root /path/to/after_runs/cut \
  --catalog-dir /path/to/catalogs \
  --only FRBXXXX FRBYYYY
```

The converter copies `_0001.fits` calibration files, writes current-schema cut H5 files, and creates `obs_info.json` in each output date directory. Use `--dry-run` for a read-only scope check, and use `--overwrite` to replace existing converted products. The required `--asd-root` explicitly selects the legacy tree to scan.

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

For split same-day directories such as `YYYYMMDD_1` and `YYYYMMDD_2`, a noise-folding validation failure triggers a search through other segments of the same date and beam. If every candidate fails validation, processing stops for that group. The selected file is recorded in each H5's `calibration_fits` attribute.

`NPOL=2` uses AA/BB for flux calibration and skips the diagnostic requiring cross-hands. `NPOL=4` supports the full noise-diode diagnostic and polarization calibration.

The noise-diode period is explicit: the default is `--noise-period-s 0.2`. Pass the nominal observation setting, for example `0.1`, `0.4`, `1`, or `2`. Folding requires at least two samples per cycle and at least one complete cycle in the calibration FITS. Only the total period is supplied; the folded profile automatically determines the On/Off phase, duration, and duty cycle. The selected nominal value is recorded as the `noise_period_s` H5 attribute.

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

Each H5 records `calibration_beam`, `calibration_fits`, `calibration_npz`, and `noise_period_s`. The [calibrated H5 contract](../README.md#calibrated-h5) defines the reuse signature and label invalidation rules. Use a separate `--cal-root` when comparing calibration or downsampling settings.

## Hand off to detection and analysis

Continue with **Detect and review burst regions** and **Analyze physical properties** in the [main README](../README.md#quick-start). Both entry points recursively discover `*_cal.h5`, so `--cal-dir` can be the batch `<cal-root>`. Review or correct the proposed regions written to H5 `attrs["bursts"]` before measuring flux, fluence, DM, RM, and polarization.
