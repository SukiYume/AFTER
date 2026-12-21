# Common-RM processing (`after.burst_sync_rm`)

Detailed reference for multi-burst joint RM measurement. Basic command and entry rules live in Section 7 of `SKILL.md`.

## Method

- **Input**: labeled `npol=4` calibrated H5 files (`attrs["bursts"]`). Each accepted region is a component. Files with `npol=2` or without `attrs["bursts"]` are skipped with a recorded warning.
- **Channel RFI**: union of stored calibration/detection channel masks, channels with non-finite I/Q/U, and (unless `--stored-masks-only`) channels recalculated from off-pulse data with `cal_rfi` on every Stokes plane plus `robust_channel_mask`. `--rfi-fft` switches the recalculation to the FFT method. Pixel masks are not applied.
- **Time-sample selection (Stokes I only)**: inside each detection box, the frequency-averaged Stokes-I profile minus its off-pulse mean is smoothed with `[0.25, 0.5, 0.25]`; samples with S/N `>= --min-time-snr` (default `7.0`) are kept. Components whose peak S/N is below `--min-peak-snr` (default `7.0`) are dropped. Selection never uses Q, U, or the RM curve.
- **Statistic**: `time_pa_power` is the sum over components and selected time samples of `|F(RM)|^2` divided by that component's single-sample off-pulse Q/U noise variance. Each sample may carry its own PA.
- **RM grid**: spacing derived automatically from the widest effective `lambda^2` span (8 samples per RMSF FWHM).
- **Empirical null**: each trial draws, per component, the same number of off-pulse samples without replacement, builds the same `time_pa_power` on a coarser grid (4 samples per RMSF FWHM), and records the maximum robust z over the whole RM range, so the look-elsewhere factor is included. `p = (exceedances + 1) / (n_null + 1)`.

## CLI flags (change only when requested)

| Flag | Default | Purpose |
|---|---|---|
| `--recursive` / `--file-list <txt>` | off / none | Scan nested directories or select an explicit list of H5 paths (one per line, absolute or relative to `--cal-dir`). |
| `--rm-min` / `--rm-max` | `-50000` / `50000` | Blind RM search range (rad m^-2). |
| `--n-null` / `--seed` | `1000` / `12110200` | Off-pulse trials (`0` disables the null) and random seed. |
| `--min-time-snr` / `--min-peak-snr` | `7.0` / `7.0` | Stokes-I sample and component S/N floors. |
| `--freq-min` / `--freq-max` / `--min-channels` | none / none / `32` | Frequency bounds (MHz) and minimum usable channels per component. |
| `--stored-masks-only` / `--rfi-fft` | off / off | Skip RFI recalculation, or recalculate with the FFT method. |
| `--load-workers <int>` | `1` | Parallel processes for loading H5s and recomputing RFI. |

## Artifacts and statuses

A run with eligible components writes `burst_sync_rm.png` (per-sample `time_pa_power` heat map, combined robust-z curve, null histogram with the 95th-percentile line), `summary.json` (parameters, components, peak RM and robust z, highest peak more than one RMSF FWHM away, empirical p, status), `curves.npz` (`rm_grid`, `time_pa_power`, `null_maxima`), and `selected_bursts.csv` (per-component peak S/N, selected samples, channels, band, off-pulse sample count). Without eligible components only `summary.json` is written. Scripts that dedisperse, rebin, or drop components in memory can pass an in-memory H5 (`io.BytesIO` with a `name`) to `load_file_components`, filter the returned components, then call `stack_search(bursts, rm_min, rm_max, n_null, seed)` and `write_plot`; the command line runs the same three steps.

| `summary.json` status | Meaning |
|---|---|
| `detected` | `p <= 0.05` and the peak lies inside the search range. |
| `boundary_peak` | `p <= 0.05` but the peak sits on a search boundary; widen or review the RM range. |
| `not_detected` | `p > 0.05` under the recorded settings. |
| `null_not_run` | Run executed with `--n-null 0`; no empirical p-value. |
| `no_eligible_components` | No component passed the NPOL, label, channel, or Stokes-I gates; inspect `warnings`. |
