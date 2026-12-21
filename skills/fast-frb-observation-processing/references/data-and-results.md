# Data and result contracts

Reference for input table formats, product schemas, single-observation launchers, and analysis status interpretation.

## Input tables

### Event table (`*_Burst.txt`)

Whitespace-separated, one row per confirmed TOA. Lines starting with `#` are comments, except a header starting with `# base project name date beam dm time` (inline `#` comments after the column names are ignored). File name is free when `--save-frb-name` or `--by-source` is passed; otherwise it must end with `_Burst.txt`.

| Column | Meaning |
|---|---|
| `base` | First component of the raw-data root without leading `/`. |
| `project` | Project directory. |
| `name` | Raw-observation source directory. |
| `date` | Observation date directory, `YYYYMMDD` or `YYYYMMDD_N`. |
| `beam` | FAST beam number `1`–`19` (`1` selects `M01`). |
| `dm` | DM in pc cm^-3 for dedispersion cutting and H5 metadata. |
| `time` | Confirmed TOA in seconds from the start of the selected raw scan (highest-frequency reference). |

The raw directory resolves to `/<base>/<project>/<name>/<date>/`. A header line declares optional columns after the first seven (write `-` to keep default):

| Optional column | Meaning |
|---|---|
| `segment_length` | Per-row cut length in raw samples (overrides `--segment-length`). |
| `output_date` | Output date directory, `YYYYMMDD` or `YYYYMMDD_N` (defaults to `date`). |
| `raw_prefix` | File-name prefix before `_<index>.fits`; selects one scan and requires continuous indices. |
| `raw_first_index`, `raw_last_index` | Inclusive FITS index bounds within the scan. |
| `start_sample` | Exact window start sample for non-centered cuts (TOA must lie inside the window). |
| `raw_start_mjd` | Expected scan start MJD (validated within 1 ms). |
| `output_start_mjd` | Shared time origin for merged same-date scans. |
| `raw_access` | Operator note printed if the raw directory is missing. |

Extra named columns are preserved and ignored. Raw FITS match `<prefix>_<index>.fits` (plain, `.xz`, `.gz`, `.bz2`, plain preferred), excluding names containing `_cal`, `_F_`, `_N_`, or `_W_`.

### Source table (`--dm-file`)

Whitespace-separated, 4, 6, or 7 columns per row; blank lines and `#` lines are ignored:

```text
FRB_name DM RA DEC [date_start date_end [target_time_reso_ms]]
```

- `FRB_name` matches the source folder under `--root-dir`.
- `RA` and `DEC` accept colon notation (`05:08:03.51 +26:03:38.5`) or Astropy strings (`05h08m03.51s +26d03m38.5s`).
- `date_start` and `date_end` are inclusive `YYYYMMDD` bounds (`-` = open); split dates (`YYYYMMDD_2`) match their first 8 digits.
- `DM` disambiguates multiple same-date rows for one source by matching each cut H5's `dm` attribute; calibration always reads DM from the cut H5. Rows of one source with the same DM cannot overlap in date.
- `target_time_reso_ms` sets saved time resolution unless overridden by `--down-time`, `--target-time-reso-ms`, or `--time-crop-samples`.

### Single-observation launchers (alternative to batch scripts)

`cut_burst_data.py` and `calibration.py` have no CLI flags (running `--help` executes them). When requested, edit the constants at the bottom of `after/cut_burst_data.py` or `after/calibration.py` before running `python cut_burst_data.py` or `python calibration.py`.

## Product files

`scripts/check_products.py` checks stage products. For analysis it verifies manifest counts, CSV rows, status counts and diagnostic paths. Use the measurement definitions below to interpret individual rows.

### Cut H5 & `obs_info.json`

- Filename: `<FRB>-<date>-Mxx-<file index>-<start sample>.h5` (negative `start_sample` written `n#########`, zero-padded before observation start).
- Datasets: `data` `(nsamp, npol, nchan)`, `freq` `(nchan,)` in MHz.
- Attrs: `start_sample`, `file_mjd`, `toa_sec`, `time_reso`, `npol`, `nchan`, `segment_length`, `obs_start_mjd`, `beam`, `dm`.
- `obs_info.json`: `source_name`, `observation_date`, `obs_start_mjd`, `obs_duration_sec` (union of scan intervals), `observations`, and `bursts` (`file`, `toa_sec`).

### Calibrated H5

- Outputs: `<cut stem>_cal.h5`, `<cut stem>.jpg`, and for `npol=4` one `<cal fits stem>_noise_cal_diagnostic.png`.
- Datasets: `data` `(4, nsamp, nchan)` Stokes I/Q/U/V in Jy, `freq` `(nchan,)` MHz, `rfi_mask` `(nsamp, nchan)` bool, `rfi_channel` `(nchan,)` bool, `gain` & `gain_err` `(nchan,)` K/Jy.
- Attrs: `file_mjd`, `obs_start_mjd`, `start_sample`, `toa_sec`, `time_reso_raw`, `time_reso`, `down_time`, `down_freq`, `plot_down_time`, `plot_down_freq`, `nchan_raw`, `nsamp_raw`, `nchan`, `nsamp`, `dm`, `beam`, `npol`, `ra`, `dec`, `rfi_fraction`, `rfi_fft`, `cal_fits`, `cal_npz`, `noise_period_s` (plus crop metadata when cropped). Older calibrated files lacking the last four optional record attributes still work in downstream stages.
- `npol=2` (AA/BB): only Stokes I is scientific; Q stores auto-power difference and U/V are zero placeholders. RM and polarization are `unavailable`.
- `npol=4`: full I/Q/U/V science path.

### Detection products

- Written into each calibrated H5: `attrs["bursts"]` (JSON list of `{time_start, time_end, freq_start, freq_end, confidence}` in **saved calibrated array** indices, exclusive end; `[]` = reviewed empty), `burst_rfi_mask`, `burst_rfi_channel`, and `burst_rfi_*` attributes.
- Written into detection output dir: `detections.json` (keyed by H5 path relative to `--cal-dir`, used for resume) and `plots/<h5 stem>_det.png`.

### Analysis products & statuses

- Outputs: `burst_results.csv`, `analysis_manifest.json` (`status`: `completed`, `no_bursts`, `running`, or `failed`), and one subdirectory per H5 (`dynamic_spectrum.png`, `rfi_channels.csv`, `baseline_profile.csv`, `burst<i>_dm.png`, `burst<i>_rm_window.png`, `burst<i>_rm.png`, `burst<i>_pol.png`, `combined_polarization.pdf`/`.png`).
- Units: `freq` / bandwidth in MHz; `time_reso` / `toa_sec` in s; `flux_peak` in Jy; `fluence` in Jy ms (`sum(profile - noise_mean) * time_reso * 1000`); `width` in ms; `dm` in pc cm^-3; `rm` in rad m^-2.
- Channel depolarization check for RM: across channel width `dnu` at frequency `nu` (Hz), `x = 2 * RM * c^2 * dnu / nu^3` rad reduces linear polarization by `sin(x)/x` (`0.9` near |RM|=4500 and `0.5` near 10800 rad m^-2 for 512 ch at 1000 MHz).
- RFI in analysis: union of stored cal/det channel masks, recalculated channel mask (I/Q/U/V for 4-pol, I for 2-pol), and robust local channel mask; default is channel-only unless `--rfi-pixel-mask` is passed.

For a single burst, `rm_contrast = (L1 - mean(L2, L3, L4)) / σ_L` with `σ_L = 1.4826 × MAD(L)` over the full RM curve. L1 is the global maximum. L2–L4 are the three highest local maxima at least one `rm_rmsf_fwhm` from L1 in RM. Each must exceed its left neighbor and equal or exceed its right neighbor where present. The spacing rule applies only to the distance from L1. The auxiliary `rm_significance` measures the height above the median in units of σ_L.

AFTER locates the main peak on the coarse grid, then refines `rm` on a local grid of 201 evenly spaced points within ±1 coarse step of that peak, clipped to the search bounds. The scores and `rm_grid_step` describe the coarse grid.

For peaks meeting the contrast threshold, read `rm_err` as a formal 1σ uncertainty in rad m^-2. AFTER computes `rm_rmsf_fwhm / (2 × S/N_L)` after derotation at the best RM. `S/N_L` is the sum of the debiased L profile over the N selected time samples divided by `sigma_p × sqrt(N)`. `sigma_p = sqrt((sigma_Q² + sigma_U²) / 2)` uses off-pulse standard deviations of the frequency-averaged Q and U profiles. L and `sigma_p` use the same Stokes I peak normalization. Check `rm_grid_step` separately when assessing peak resolution.

| Field / state | Meaning |
|---|---|
| `properties_status=ok` / `invalid` | Intensity gates passed (`>=1` valid channel, `>=2` finite off-pulse samples with positive variance, finite burst profile), or failed (NaN measurements with `properties_error_reason`). |
| `dm_status=ok` / `failed` / `invalid` | Finite DM + error returned; DM search raised an error; or skipped due to invalid intensity data. |
| `pol_status=ok` / `unavailable` / `invalid` / `failed` | Polarization completed; `npol=2` data; insufficient RM time samples or `<2` channels; or exception raised. |
| `rm_status=detected` | `rm_contrast >= rm_contrast_threshold` (1.8), interior peak, and finite positive `rm_err`. |
| `rm_status=not_detected` | Contrast is below threshold. `rm_err` is NaN. |
| `rm_status=boundary_peak` | Contrast meets the threshold at a search edge. Review the RM range before reporting a detection. |
| `rm_status=invalid` | Insufficient data, fewer than three competing peaks, zero MAD, non-finite RM or contrast, or invalid error for an interior peak meeting the threshold. |
| `rm_status=failed` / `unavailable` | Polarization analysis raised an exception or the observation has only two products. |

The dashboard uses `rm_status` first, then `rm_contrast` if the status column is absent. Only legacy tables missing both columns use `rm_significance` with `--rm-significance-threshold` (default 5). Reliable rows also require finite RM, finite positive error, and `ok` intensity and polarization states when present.
