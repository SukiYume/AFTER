# Data and result contracts

Use this reference to write input tables, to look up what a product holds when a check reports a problem, and to interpret analysis results. Inspect the active code when a field or option is missing here.

## Input tables

### Event table

The batch cutter reads a whitespace-separated event table with one row per confirmed TOA. Lines starting with `#` are comments, except a commented header line, which still declares columns. The file name is free when `--save-frb-name` or `--by-source` is given; otherwise the cutter takes the source name from a file named `<FRB>_Burst.txt`.

| Column | Meaning |
|---|---|
| `base` | First component of the raw-data root, without the leading `/`. |
| `project` | Project directory. |
| `name` | Raw-observation source directory. |
| `date` | Observation date directory, `YYYYMMDD` or `YYYYMMDD_N`. |
| `beam` | FAST beam number from 1 to 19; `1` selects `M01`. |
| `dm` | DM in pc cm^-3 used for the cut window and stored in the H5. |
| `time` | Confirmed TOA in seconds from the start of the selected raw scan. |

The raw directory is `/<base>/<project>/<name>/<date>/`. Rows are grouped by raw directory, beam, DM, window length, scan selection, and output date, and each group is cut from one raw scan.

A header line starting with `base project name date beam dm time`, plain or commented (`# base project ...`), declares the columns after the first seven. Without a header, everything after the seventh column is ignored, so a per-row window length requires the header. Write `-` in an optional column to keep its default.

| Optional column | Meaning |
|---|---|
| `segment_length` | Cut length of this row in raw samples; takes priority over `--segment-length`. |
| `output_date` | Output date directory, `YYYYMMDD` or `YYYYMMDD_N`; defaults to `date`. |
| `raw_prefix` | File-name part before `_<index>.fits`. It selects one scan when a directory holds several and requires a continuous index sequence. |
| `raw_first_index`, `raw_last_index` | Bounds on the FITS index within the scan. |
| `start_sample` | Exact start sample of the cut window. Use it for the two adjacent cuts of a split group (`toa_plan.py --split` gives the values), or to keep an established window when the TOA was rounded to two decimals; the TOA must lie inside the window. |
| `raw_start_mjd` | Expected start MJD of the scan. The run stops when the selected files start more than 1 ms away from it. |
| `output_start_mjd` | Shared time origin for scans merged into one output date. File names and `start_sample` count from this origin; `file_mjd` keeps the physical sample time. |
| `raw_access` | Account that can read the raw data; it appears only in the error for a missing raw directory. |

Other named columns stay in the table as provenance and are ignored. The reader rejects a row with fewer than seven columns or fewer columns than the header, a beam outside 1–19, a negative or non-finite `dm` or `time`, a non-positive `segment_length`, or a malformed date. Correct the table when a row is rejected.

A raw FITS is named `<prefix>_<index>.fits` with the beam written as `Mxx` in the prefix, for example `<source>_tracking-M01_0001.fits`; `raw_prefix` is that prefix. Files may be plain or compressed (`.xz`, `.gz`, `.bz2`), and the plain copy is used when both exist. Files whose names contain `_cal`, `_F_`, `_N_`, or `_W_` are left out of the science sequence.

### Source table

Batch calibration reads the table named by `--dm-file`, one row per source and epoch, with 4, 6, or 7 columns. Blank lines and lines starting with `#` are ignored, so write a column-name line as such a comment:

```text
FRB_name DM RA DEC [date_start date_end [target_time_reso_ms]]
```

- `FRB_name` equals the source directory under `--root-dir`. A source without a directory is skipped with a message.
- `DM` matters only when a date matches several rows of one source: the row whose DM equals the `dm` stored in the cut H5 is used. A single matching row is used whatever its DM, and the calibration itself reads the DM from each cut H5.
- `RA` and `DEC` use colon notation (`05:08:03.51 +26:03:38.5`) or an Astropy unit string (`05h08m03.51s +26d03m38.5s`).
- `date_start` and `date_end` are inclusive `YYYYMMDD` bounds, and `-` leaves a bound open. A split output date such as `YYYYMMDD_2` is matched by its first eight digits.
- `target_time_reso_ms` is the saved time resolution for that epoch. An explicit `--down-time`, `--target-time-reso-ms`, or `--time-crop-samples` takes priority over it.

Rows of one source with the same DM must not overlap in date, and every cut must match exactly one row. The run stops otherwise; correct the table.

## Product files

`scripts/check_products.py` checks the files of each stage against the contracts below.

### Cut H5

A cut is named `<FRB>-<date>-Mxx-<file index>-<start sample>.h5`. The file index is the four-digit position, within the selected scan, of the raw FITS that contains the window center. The start sample has nine digits, and a negative start is written as `n` followed by its absolute value.

`data` is `(nsamp, npol, nchan)` and `freq` is `(nchan,)` in MHz. The attributes are `start_sample`, `file_mjd`, `toa_sec`, `time_reso`, `npol`, `nchan`, `segment_length`, `obs_start_mjd`, `beam`, and `dm`.

### Observation summary

Each cut date directory has one `obs_info.json` with `source_name`, `observation_date`, `obs_start_mjd`, `obs_duration_sec`, `observations`, and `bursts`.

- Each `observations` entry describes one raw scan: `beam`, `obs_start_mjd`, `obs_duration_sec`, `obs_duration_method`, `raw_data_host`, `raw_data_path`, `raw_first_file`, `raw_last_file`, `raw_file_count`, `raw_time_reso`, `raw_first_file_nsamp`, and `raw_last_file_nsamp`.
- The top-level `obs_duration_sec` is the union of the scan intervals, so simultaneous beams count once.
- Each `bursts` entry holds `file` and `toa_sec`, measured from the top-level `obs_start_mjd`.

The summary is rebuilt from the scan records and the H5 files present in the directory; `check_products.py cut` compares its burst list with the cut files.

### Calibrated H5

Calibrating `<cut stem>.h5` writes `<cut stem>_cal.h5` and the quicklook `<cut stem>.jpg`. Four-product data also get `<calibration FITS stem>_noise_cal_diagnostic.png`.

| Dataset | Content |
|---|---|
| `data` | `(4, nsamp, nchan)`, Stokes I/Q/U/V in Jy. |
| `freq` | `(nchan,)`, MHz. |
| `rfi_mask` | `(nsamp, nchan)` bool, pixel mask from calibration. |
| `rfi_channel` | `(nchan,)` bool, channel mask from calibration. |
| `gain`, `gain_err` | `(nchan,)`, K/Jy. |

The attributes are `file_mjd`, `obs_start_mjd`, `start_sample`, `toa_sec`, `time_reso_raw`, `time_reso`, `down_time`, `down_freq`, `plot_down_time`, `plot_down_freq`, `nchan_raw`, `nsamp_raw`, `nchan`, `nsamp`, `dm`, `beam`, `npol`, `ra`, `dec`, `rfi_fraction`, `rfi_fft`, `cal_fits`, `cal_npz`, and `noise_period_s`. A cropped product also records `source_file_mjd`, `source_start_sample`, and `time_crop_start_raw`, with `time_crop_samples` for a raw-sample crop or `target_time_reso`, `time_crop_stage`, `nsamp_before_output_crop`, `output_time_samples`, and `time_crop_start_downsampled` for a crop after downsampling.

Products written before `rfi_fft`, `cal_fits`, `cal_npz`, and `noise_period_s` were recorded lack these four attributes. Later stages do not read them; the check lists such files without failing, and their calibration settings cannot be compared with a request.

### Detection products

Detection adds to each calibrated H5:

- `attrs["bursts"]`, a JSON list. Each region has `time_start`, `time_end`, `freq_start`, `freq_end`, and `confidence`. An empty list records a reviewed file without bursts.
- Datasets `burst_rfi_mask` and `burst_rfi_channel`, recomputed from the samples outside the accepted regions.
- Attributes `burst_rfi_fraction`, `burst_rfi_channel_count`, `burst_rfi_noise_sample_count`, `burst_rfi_method`, and `burst_rfi_source`.

The detection output directory holds `detections.json`, keyed by each H5 path relative to `--cal-dir` with `bursts` and `has_burst`, and `plots/<h5 stem>_det.png`.

### Analysis products

The analysis output directory holds `burst_results.csv`, `analysis_manifest.json`, and one subdirectory per H5. The subdirectory contains `dynamic_spectrum.png`, `rfi_channels.csv`, and `baseline_profile.csv`. Each region adds the plots of the measurements that ran: `burst<i>_dm.png`, `burst<i>_rm_window.png`, `burst<i>_rm.png`, and `burst<i>_pol.png`. A file with a polarization measurement also gets `combined_polarization.pdf` and its PNG.

`burst_results.csv` has one row per accepted region:

| Group | Columns |
|---|---|
| Identity | `file_name`, `burst_idx` |
| Intensity | `toa_mjd`, `flux_peak`, `flux_err`, `flux_err_sys`, `fluence`, `fluence_err`, `fluence_err_sys`, `width`, `width_err`, `width_gauss`, `width_gauss_err`, `snr`, `freq_low`, `freq_high`, `bandwidth`, `bandwidth_gauss`, `bandwidth_gauss_err` |
| Intensity state | `properties_status`, `properties_error_reason`, `valid_channel_count`, `noise_sample_count` |
| DM | `dm`, `dm_err`, `dm_status`, `dm_error_reason` |
| RM and polarization | `rm`, `rm_err`, `rm_significance`, `linear_frac`, `linear_frac_err`, `circular_frac`, `circular_frac_err`, `center_freq`, `pol_status`, `pol_error_reason`, `rm_status`, `rm_error_reason` |
| RM search record | `rm_search_min`, `rm_search_max`, `rm_significance_threshold`, `rm_grid_size`, `rm_grid_step`, `rm_rmsf_fwhm`, `rm_grid_samples_per_fwhm`, `rm_time_indices`, `rm_time_sample_count`, `rm_time_start_ms`, `rm_time_end_ms`, `rm_time_peak_snr`, `rm_peak_fraction`, `rm_min_time_snr`, `rm_freq_channel_count`, `rm_freq_low_mhz`, `rm_freq_high_mhz` |
| Run record | `rfi_channel_count`, `rfi_pixel_mask_applied`, `bootstrap_seed`, `n_boot` |

## Coordinates, units, and input validity

- `freq` is in MHz. `TBIN`, `time_reso_raw`, `time_reso`, and `toa_sec` use seconds. `segment_length` uses raw samples. Burst-label bounds use indices in the **saved calibrated array**, with exclusive end indices.
- Cut `toa_sec` is relative to the raw observation start from `STT_IMJD + (STT_SMJD + STT_OFFS)/86400`. The dedispersion reference is the highest frequency in the supplied channel axis.
- `file_mjd` identifies sample zero of the saved product. A cut that starts before the observation keeps its negative `start_sample`, and the missing samples are zero-padded.
- `time_reso` already includes saved downsampling. Analysis uses this effective interval directly; target downsampling factors are relative to the raw input.
- Peak flux is in Jy. Fluence is the time integral of mean spectral flux density in the accepted, RFI-filtered burst band, in Jy ms: `sum(profile - noise_mean) * time_reso * 1000`. Widths are in ms, and `freq_low`, `freq_high`, and bandwidths are in MHz. Record the band and saved resolution when comparing observations. Isotropic energy requires additional source-distance and spectral assumptions supplied for that separate task.
- DM uses pc cm^-3; RM uses rad m^-2. The result table records the search bounds and the actual RM grid.

`check_products.py` covers array dimensions, the frequency axis, and label bounds. The original product count is the `npol` attribute of every cut and calibrated H5, printed by the cut and cal checks; read it there. It selects the scientific path:

| Original products | Valid scientific path |
|---|---|
| `npol=2`, AA/BB | I, flux, fluence, width and DM. RM/polarization are `unavailable`. |
| `npol=4`, supported four-product input | I/Q/U/V, including RM/polarization when effective data permit. |
| No `npol` attribute | Detection, analysis, and the common-RM search stop on the file. Recover the product count from the raw FITS; adding the attribute is a metadata migration that needs explicit authorization. |

Calibrated two-product files store four planes for compatibility: Q is the auto-power difference and U/V are placeholders. Use the I-only science path for these observations.

Current detection, analysis, and common-RM consumers require the lowercase H5 attribute `npol`. Use files that satisfy the current data contract. Metadata migration is a separate, explicitly authorized operation; normal processing reads the required fields directly.

## Analysis gates and measurement scope

Analysis enforces its own gates. It stops on a missing or malformed label list and on label bounds outside the saved array. A region needs at least one usable channel in its burst band and enough finite off-pulse samples to estimate a positive noise variance; current intensity measurements require at least two finite background samples and a finite burst profile throughout the accepted interval. A region that fails a gate stays in the table with an invalid status, NaN measurements, and a specific reason. Review the amount and quality of background as part of the scientific assessment; the numerical minimum only establishes computability.

A missing label list requires recovery. An accepted empty list records a reviewed file with zero retained regions.

Four-product analysis recalculates RFI from all I/Q/U/V planes; two-product analysis uses I. Stored calibration channels, stored detection channels, recalculated channels, and robust local channel masks form the final union. The default applies channel masks only; `--rfi-pixel-mask` explicitly enables the additional time-frequency masks. Detection-stage RFI uses I/V for four products and I for two products.

Intensity properties use the complete accepted time interval and accepted valid burst band. Individual RM/polarization use strong Stokes-I time samples selected by `--rm-peak-fraction` and `--rm-min-time-snr`, with optional `--rm-freq-min`/`--rm-freq-max`. Inspect `rm_time_indices`, `rm_time_sample_count`, and the RM frequency fields.

## Result states

`properties_status` describes intensity computability; `dm_status` and `pol_status` describe their processing paths. `pol_status="ok"` means the polarization computation completed. `rm_status` supplies the RM interpretation.

| Field/state | Meaning and action |
|---|---|
| `properties_status=ok` | Intensity measurement gates passed. Review uncertainty and systematics. |
| `properties_status=invalid` | Read `properties_error_reason`, valid-channel count, and background count. Values are NaN. |
| `dm_status=ok` | A finite DM measurement and uncertainty were returned. |
| `dm_status=failed` | A DM search raised an error; retain the error reason and resolve the failure. |
| `dm_status=invalid` | Upstream intensity data failed validation; DM measurement is unavailable for that region. |
| `pol_status=failed` | Polarization processing raised an error; report the exception. |
| `pol_status=unavailable` | Original AA/BB data lack the needed polarization products. |
| `pol_status=invalid` | Effective RM time samples, channels, or upstream intensity data are insufficient. |
| `rm_status=detected` | The RM peak passes the current significance/error criteria and lies inside the search range. Inspect its diagnostics. |
| `rm_status=not_detected` | A completed valid search falls below the threshold in the recorded range and data conditions. |
| `rm_status=boundary_peak` | A significant peak lies on the search boundary. Reassess the range before a detection claim. |
| `rm_status=failed/invalid/unavailable` | Preserve the corresponding computational or input limitation. |

Interpret individual-RM significance as peak contrast relative to the RM curve's robust scatter, with a current threshold of 5. The common-RM tool calibrates full-search false-alarm probabilities with off-pulse trials. The table holds `rm_search_min`, `rm_search_max`, `rm_grid_step`, `rm_grid_size`, `rm_rmsf_fwhm`, `rm_significance_threshold`, and the RM error and reason; quote them with a result.

Interpret RM-corrected linear polarization and PA together with RM reliability. Base circular-polarization conclusions on the available Stokes products, calibration, selected time/frequency samples, S/N, and errors. The dashboard applies a reliable-RM condition to its combined polarization display; assess circular-polarization non-detection from its own measurement evidence.

## Run completion

`analysis_manifest.json` records the run status, parameters, analyzed files, file/region counts, row counts, and result-state counts.

- `completed`: processing completed; inspect the per-measurement statuses, including any failed or invalid rows.
- `no_bursts`: every supplied H5 has an accepted empty label list. The current CSV contains headers and zero data rows.
- `running` or `failed`: retain that execution state and its reason. Resolve the incomplete run before interpreting or summarizing scientific measurements.

The CSV is invalidated when a new analysis run begins. The dashboard checks the manifest state when a manifest accompanies `burst_results.csv`.
