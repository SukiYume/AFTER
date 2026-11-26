# Common-RM processing

Use this mode for a requested common-RM search. Run it from the repository root with run-specific paths and justified RM bounds:

```bash
python -m after.burst_sync_rm \
  --cal-dir <cal-root>/<FRB>/<date> \
  --output-dir <joint-rm>/<FRB>/<date> \
  --rm-min -1000 \
  --rm-max 1000 \
  --test-window full:-1000:1000 \
  --n-null 1000
```

Select an output directory that has yet to be created; the CLI requires a new directory. Add `--recursive` when H5 files occupy nested directories, or pass `--file-list` with one H5 path per line to choose the files. Declare the RM test windows before inspecting search results: repeat `--test-window NAME:LOW:HIGH`, each inside the RM bounds. Set `--rm-min` and `--rm-max` for the science case, because the defaults span ±50000 rad m^-2.

The selection, RFI, weighting, and null-trial options keep their defaults unless the request sets them; `--help` lists them. Change one only with a stated reason, and record it with the run.

## Input and selection

- The search needs four original polarization products and accepted H5 labels. It reads `npol` from each file and skips two-product files with a recorded reason.
- The saved frequency resolution must suit the requested absolute RM (channel-width criterion in section 5 of `SKILL.md`). Evaluate it here only when the bounds exceed those considered at calibration or the files were calibrated outside this run, and use a sufficiently fine calibrated product when channel averaging limits the search.
- Each accepted region is a component. The search masks the union of stored and recalculated **channel-level** RFI; leave that default in place.
- Candidate time samples are selected from Stokes I alone, above the absolute S/N floor. The tool ranks the samples jointly and keeps the prefix that maximizes `sum(I_sample_S/N**2) / sqrt(n_selected)`.
- The synchronization unit is a selected time sample, so all retained samples can come from one strong component. Report the actual contributing components and their influence.

## Methods and significance

The tool computes two PA-independent statistics; report both. `time_pa_power` is the sum of per-time Faraday powers normalized by Q/U noise variance, and `linear_degree_stack` is the fixed-weight stack of standardized per-component RM-versus-linear-degree curves.

Significance comes from off-pulse trials with matching time-sample counts and channel masks. State the RM window to which each empirical p-value applies, and compare a result only with the null calibration of the same window.

The RM grid is derived automatically from the effective lambda-squared coverage; the user supplies only the bounds. The run summary records the spacing, RMSF FWHM, and grid size.

## Verify and report

Read `run_summary.json` and `run_manifest.json` first; they record the status, the selection, and the counts. Confirm that the artifacts for that status exist (`burst_sync_rm_summary.csv`, `selected_bursts.csv`, `time_sample_selection.csv`, `leave_one_burst_out.csv`, and `burst_sync_rm.png`) and look at the plot. The tables are written by the same run as the summary, so read them for the report and skip a cross-check of their counts.

A run with eligible components also writes `burst_sync_rm_curves.npz`; completed null trials add `offpulse_null_maxima.npz` and `offpulse_pool_indices.npz`. A `no_eligible_components` result contains status summaries, selection tables, and an explanatory plot, with `artifacts.curves` set to null. Expect the artifact set that matches the status.

- `robust_both_methods` records empirical p-values at or below 0.01 for both methods and peak agreement within one RMSF in the summary's primary window.
- `marginal_both_methods` records consistent peaks with both p-values at or below 0.05.
- One-method detections and `both_methods_peak_disagreement` retain their recorded method and peak limitations.
- `no_robust_detection` describes the completed tests under the declared settings.
- `null_not_run` records missing null calibration.
- `no_eligible_components` records that selection retained no usable components; inspect the reasons and original NPOL before interpretation.

`both_methods` identifies the two statistics in a status name. Read the full status for detection and peak-agreement outcomes, and report contributing-component counts separately. Interpret leave-one-component-out stability when enough components remain; a header-only leave-one-out table is expected when every selected sample comes from one component.
