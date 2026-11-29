# Common-RM processing (`after.burst_sync_rm`)

Detailed reference for multi-burst joint RM measurement. Basic command and entry rules live in Section 7 of `SKILL.md`.

## Method and selection defaults

- **Input**: labeled `npol=4` calibrated H5 files (`attrs["bursts"]`). Each accepted region is a component; `npol=2` files are skipped with a recorded reason.
- **Channel RFI**: union of stored calibration/detection channel masks, recalculated all-Stokes channel mask, and robust local channel mask (`--stored-masks-only` skips recalculation; `--rfi-fft` switches recalculation to FFT). Pixel masks are not applied.
- **Time-sample selection (Stokes I only)**: candidate samples above `--min-time-snr` (default `5.0`) from components above `--min-peak-snr` (default `5.0`) are ranked across all components; the retained prefix maximizes `sum(I_sample_S/N^2) / sqrt(n_selected)`. Because selection is per sample, all retained samples can come from a single bright component — always report the actual contributing component count.
- **Two PA-independent statistics**:
  - `time_pa_power`: sum over components and selected time samples of `|F_bt(RM)|^2` normalized by per-time Q/U noise variance.
  - `linear_degree_stack`: fixed-weight stack of robustly standardized per-component RM-vs-linear-degree curves (`--curve-weighting equal` default, or `peak-snr` capped by `--max-weight-ratio 4.0`).
- **RM grid and null trials**: RM grid spacing is derived automatically from the widest effective `lambda^2` span (8 samples per RMSF FWHM). Off-pulse null trials (`--n-null 1000`, `--seed 12110200`) preserve per-component sample counts and channel masks and calibrate look-elsewhere empirical p-values inside each pre-declared `--test-window NAME:LOW:HIGH`.

## Optional CLI flags (change only when requested)

| Flag | Default | Purpose |
|---|---|---|
| `--recursive` / `--file-list <txt>` | off / none | Scan nested directories or select an explicit list of H5 paths (one per line). |
| `--run-label <str>` | none | Label written into summary tables, JSON, and figure title. |
| `--test-window NAME:LOW:HIGH` | full grid | Repeatable pre-declared RM search window for empirical p-values. |
| `--n-null <int>` / `--null-pool-size <int>` | `1000` / `0` | Number of off-pulse trials (`0` disables null) and max off-pulse pool per component (`0` = all). |
| `--min-time-snr` / `--min-peak-snr` | `5.0` / `5.0` | Stokes-I sample and component S/N floors. |
| `--max-bursts <int>` | none | Retain only the top-N components by Stokes-I peak S/N. |
| `--freq-min` / `--freq-max` / `--min-channels` | none / none / `32` | Frequency bounds (MHz) and minimum usable channels per component. |
| `--curve-weighting` / `--max-weight-ratio` | `equal` / `4.0` | Weighting for `linear_degree_stack`. |
| `--load-workers <int>` | `1` | Parallel processes for loading H5s and recomputing RFI. |

## Expected artifacts and summary statuses

Always written: `run_summary.json`, `run_manifest.json`, `burst_sync_rm_summary.csv`, `burst_sync_rm_summary.txt`, `selected_bursts.csv`, `time_sample_selection.csv`, `leave_one_burst_out.csv`, and `burst_sync_rm.png`. Eligible runs also write `burst_sync_rm_curves.npz`; completed null runs (`--n-null > 0`) add `offpulse_null_maxima.npz` and `offpulse_pool_indices.npz`.

| `run_summary.json` status | Meaning |
|---|---|
| `robust_both_methods` | Both statistics reach empirical `p <= 0.01` and peaks agree within 1 RMSF FWHM in the primary window. |
| `marginal_both_methods` | Consistent peaks within 1 RMSF FWHM with both `p <= 0.05`. |
| `both_methods_peak_disagreement` | Both reach `p <= 0.01`, but peaks differ by > 1 RMSF FWHM; report the disagreement. |
| `one_method_detected_consistent` / `one_method_detected_peak_disagreement` | Only one statistic reaches `p <= 0.01`; report which method detected and peak agreement. |
| `no_robust_detection` | Completed tests below detection thresholds under the declared settings. |
| `null_not_run` | Run executed with `--n-null 0`; no empirical p-values available. |
| `no_eligible_components` | No components passed selection/NPOL/channel gates; inspect `warnings` and input `npol`. |

When only one component contributes all selected samples, `leave_one_burst_out.csv` is header-only by design.
