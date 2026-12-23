# Common-RM Search (`after.burst_sync_rm`)

## Method

- **Components:** every accepted region of a labeled `npol=4` H5 file is one component. Files with `npol=2` or without `attrs["bursts"]` are skipped with a recorded warning.
- **Time samples:** chosen from Stokes I alone, so the selection cannot favor an RM. Inside each detection box, the frequency-averaged profile minus its off-pulse mean is smoothed with `[0.25, 0.5, 0.25]`, and samples with S/N of at least `--min-time-snr` are kept. Components whose peak S/N is below `--min-peak-snr` are dropped.
- **Statistic:** `time_pa_power` sums `|F(RM)|^2`, divided by the component's single-sample off-pulse Q/U noise variance, over all components and selected samples. Every sample may carry its own PA.
- **Empirical null:** each trial draws as many off-pulse samples per component as were selected, without replacement, and records the maximum robust z over the whole RM range, which includes the look-elsewhere factor. `p = (exceedances + 1) / (n_null + 1)`.
- **RM grid:** derived from the widest effective `lambda^2` span, with 8 samples per RMSF FWHM, and 4 in the trials.
- **Channel RFI:** the stored calibration and detection masks, channels with non-finite I/Q/U, and channels flagged again from off-pulse data. Pixel masks are not applied.

## Options

| Option | Default | Purpose |
|---|---|---|
| `--recursive`, `--file-list <txt>` | off, none | Scan nested directories, or read H5 paths from a list, one per line, absolute or relative to `--cal-dir` |
| `--rm-min`, `--rm-max` | `-50000`, `50000` | Search range in rad m^-2 |
| `--n-null`, `--seed` | `1000`, `12110200` | Off-pulse trials (`0` turns the test off) and random seed |
| `--min-time-snr`, `--min-peak-snr` | `7`, `7` | Stokes-I S/N floors of samples and components |
| `--freq-min`, `--freq-max`, `--min-channels` | none, none, `32` | Band in MHz and the least usable channels per component |
| `--stored-masks-only`, `--rfi-fft` | off, off | Use only the stored masks, or flag again with the FFT method |
| `--load-workers` | `1` | Processes that load files and flag RFI; `4` suits large batches |

## Products and Statuses

- `burst_sync_rm.png`: per-sample `time_pa_power` map, combined robust-z curve, and null histogram with its 95th percentile.
- `summary.json`: parameters, components, peak RM and robust z, the highest peak more than one RMSF FWHM away, empirical p, and `status`.
- `curves.npz`: `rm_grid`, `time_pa_power`, and `null_maxima`.
- `selected_bursts.csv`: peak S/N, selected samples, channels, band, and off-pulse samples of each component.

| `status` | Meaning |
|---|---|
| `detected` | `p <= 0.05` with the peak inside the range |
| `boundary_peak` | `p <= 0.05` with the peak on a boundary; widen or review the range |
| `not_detected` | `p > 0.05` under the recorded settings |
| `null_not_run` | `--n-null 0`, so there is no empirical p |
| `no_eligible_components` | No component passed the gates; only `summary.json` is written, and its `warnings` say why |

A script that dedisperses, rebins, or drops components in memory can pass an in-memory H5 (`io.BytesIO` with a `name`) to `load_file_components`, filter the components it returns, and call `stack_search(bursts, rm_min, rm_max, n_null, seed)` and `write_plot`, the same steps as the command line.
