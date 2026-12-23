# Data and Result Contracts

## Event Table

`*_Burst.txt`, whitespace-separated, one row per confirmed TOA. Lines starting with `#` are comments, except a header that starts with `# base project name date beam dm time`. Without `--save-frb-name` or `--by-source`, the file name must be `<FRB>_Burst.txt` and names the outputs.

| Column | Meaning |
|---|---|
| `base`, `project`, `name`, `date` | The raw directory is `/<base>/<project>/<name>/<date>/`: `base` is its first component without the leading `/`, `name` the raw source directory, and `date` is `YYYYMMDD` or `YYYYMMDD_N` |
| `beam` | Integer beam number `1`–`19`; `1` selects `M01` |
| `dm` | DM in pc cm^-3 for dedispersion and the H5 metadata |
| `time` | Confirmed TOA in seconds from the start of the selected scan, at the highest frequency |

The header can declare further columns after these seven; `-` keeps a column's default:

| Optional column | Meaning |
|---|---|
| `segment_length` | Cut length of this row in raw samples, over `--segment-length` |
| `output_date` | Output date directory, `YYYYMMDD` or `YYYYMMDD_N`; default `date` |
| `raw_prefix` | File-name prefix before `_<index>.fits`; selects one scan and requires continuous indices |
| `raw_first_index`, `raw_last_index` | Inclusive FITS index bounds within the scan |
| `start_sample` | Exact first sample of a cut that is not centered on its TOA; the TOA must lie inside the window |
| `raw_start_mjd` | Expected scan start, checked within 1 ms |
| `output_start_mjd` | Shared time origin for merged scans of one date |
| `raw_access` | Note printed when the raw directory is missing, such as the account that can read it |

Other named columns are ignored. Raw files match `<prefix>_<index>.fits`, plain or compressed as `.xz`, `.gz`, or `.bz2`, with the plain copy preferred; names containing `_cal`, `_F_`, `_N_`, or `_W_` are excluded.

## Source Table

The `--dm-file` of calibration, whitespace-separated, with 4, 6, or 7 columns; blank lines and `#` lines are ignored:

```text
FRB_name DM RA DEC [date_start date_end [target_time_reso_ms]]
```

- `FRB_name` matches the source folder under `--root-dir`.
- `RA` and `DEC` take colon notation (`05:08:03.51 +26:03:38.5`) or Astropy strings (`05h08m03.51s +26d03m38.5s`).
- `date_start` and `date_end` are inclusive `YYYYMMDD` bounds, with `-` for an open end; split dates such as `YYYYMMDD_2` match by their first 8 digits.
- `DM` only tells apart several rows of one source on the same date, by the `dm` attribute of each cut H5; calibration takes the DM from the cut H5. Rows of one source with the same DM must not overlap in date.
- `target_time_reso_ms` sets the saved time resolution unless `--down-time`, `--target-time-reso-ms`, or `--time-crop-samples` is given.

## Single-Observation Launchers

`python cut_burst_data.py` and `python calibration.py` replace the batch scripts when the user asks for them. They have no command-line options, and `--help` starts the processing too: edit the settings at the bottom of `after/cut_burst_data.py` or `after/calibration.py` first.

## Cut Products

- `<FRB>-<date>-Mxx-<file index>-<start sample>.h5`. A cut that begins before the observation writes its negative `start_sample` as `n` and nine digits.
- `data` is `(nsamp, npol, nchan)`, and `freq` is in MHz. `toa_sec` counts from `obs_start_mjd`.
- `obs_info.json` holds the scans in `observations`, each cut's `file` and `toa_sec` in `bursts`, and `obs_duration_sec`, the union of the scan intervals.

## Calibrated Products

- `<cut stem>_cal.h5`, a quicklook `<cut stem>.jpg`, and for `npol=4` a `<cal fits stem>_noise_cal_diagnostic.png`.
- `data` is `(4, nsamp, nchan)`, Stokes I/Q/U/V in Jy; `freq` is in MHz, `gain` and `gain_err` in K/Jy, and `rfi_mask` and `rfi_channel` are boolean. `time_reso` is the saved interval in s, and `time_reso_raw` the raw one.
- With `npol=2` (AA/BB) only Stokes I is scientific: Q holds the difference of the two powers, and U and V are zero placeholders.

## Detection Products

- In each calibrated H5: `attrs["bursts"]`, a JSON list of `{time_start, time_end, freq_start, freq_end, confidence}` in indices of the **saved** array with exclusive ends, where `[]` means reviewed without a burst; and `burst_rfi_mask`, `burst_rfi_channel`, and the `burst_rfi_*` attributes.
- In the detection directory: `detections.json`, keyed by the H5 path relative to `--cal-dir`, and `plots/<h5 stem>_det.png`.

## Analysis Products and Statuses

The analysis directory holds `burst_results.csv`, `analysis_manifest.json` (`status` `completed`, `no_bursts`, `running`, or `failed`), and one folder per H5 with `dynamic_spectrum.png`, `rfi_channels.csv`, `baseline_profile.csv`, `burst<i>_dm.png`, `burst<i>_rm_window.png`, `burst<i>_rm.png`, `burst<i>_pol.png`, and `combined_polarization.pdf`/`.png`.

Units: frequency and bandwidth in MHz, `time_reso` and `toa_sec` in s, `flux_peak` in Jy, `width` in ms, `dm` in pc cm^-3, `rm` and `rm_err` in rad m^-2, and `fluence` in Jy ms as `sum(profile - noise_mean) * time_reso * 1000`.

The analysis masks whole channels: those flagged during calibration or detection, those flagged again from the off-burst data of all four planes (`npol=2`: Stokes I alone), and those a robust local test flags. `--rfi-pixel-mask` adds pixel masks.

| Status | Meaning |
|---|---|
| `properties_status` | `ok`, or `invalid` without a valid channel, two finite off-pulse samples of positive variance, and a finite burst profile; the measurements are then NaN and `properties_error_reason` says why |
| `dm_status` | `ok`, `failed` when the DM search raised an error, or `invalid` when the intensity data are invalid |
| `pol_status` | `ok`, `unavailable` for `npol=2`, `invalid` with too few RM time samples or fewer than two channels, or `failed` on an exception |
| `rm_status=detected` | `rm_contrast` reaches `rm_contrast_threshold` (1.8) at an interior peak with a finite positive `rm_err` |
| `rm_status=not_detected` | The contrast is below the threshold, and `rm_err` is NaN |
| `rm_status=boundary_peak` | The contrast reaches the threshold at an edge of the search; review the RM range before reporting a detection |
| `rm_status=invalid` | Too little data, fewer than three competing peaks, zero MAD, a non-finite RM or contrast, or no valid error for an interior peak above the threshold |
| `rm_status=failed`, `unavailable` | The polarization analysis raised an exception, or the data have two products |

For a single burst, `rm_contrast = (L1 - mean(L2, L3, L4)) / σ_L` over the full RM curve of linear polarization L, with `σ_L = 1.4826 × MAD(L)`. L1 is the global maximum, and L2–L4 are the three highest local maxima at least one `rm_rmsf_fwhm` away from it. The auxiliary `rm_significance` is the height of L1 above the median in units of σ_L. These scores and `rm_grid_step` describe the coarse grid; `rm` is refined on 201 evenly spaced points within ±1 coarse step of the main peak.

`rm_err` is the formal 1σ uncertainty of a peak that reaches the threshold: `rm_rmsf_fwhm / (2 × S/N_L)`. After derotation at the best RM, `S/N_L` is the debiased L summed over the N selected time samples and divided by `sigma_p × sqrt(N)`, where `sigma_p = sqrt((sigma_Q² + sigma_U²) / 2)` comes from the off-pulse standard deviations of the frequency-averaged Q and U profiles.

The dashboard decides RM reliability by `rm_status`, then by `rm_contrast` when the status column is absent. Only old tables without both columns use `rm_significance` with `--rm-significance-threshold` (default 5). A reliable row also needs a finite RM, a finite positive error, and `ok` intensity and polarization states where these columns exist.
