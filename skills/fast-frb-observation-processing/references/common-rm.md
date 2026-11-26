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

- Require four original polarization products and accepted H5 labels. Two-product files are skipped with a recorded reason. Inspect legacy NPOL provenance.
- Verify saved frequency resolution for the requested absolute RM. Use a sufficiently fine calibrated product when channel averaging limits the search.
- Each accepted region is a component. Use the union of stored and recalculated **channel-level** RFI masks. Keep the production channel-only policy.
- Candidate time samples are selected using Stokes I alone, above the absolute S/N floor. Rank samples jointly and retain the prefix maximizing `sum(I_sample_S/N**2) / sqrt(n_selected)`.
- The synchronization unit is a selected time sample. All retained samples can come from one strong component. Report the actual contributing components and their influence in the run result.

## Methods and significance

Report both production PA-independent statistics: `time_pa_power`, the sum of per-time Faraday powers normalized by Q/U noise variance, and `linear_degree_stack`, the fixed-weight stack of standardized per-component RM-versus-linear-degree curves. Preserve their recorded selection and weighting rules.

Use off-pulse trials with matching time-sample counts and channel masks for significance. State the RM window to which each empirical p-value applies. Compare results only with the matching window's null calibration.

The RM grid is derived automatically from effective lambda-squared coverage. Users supply RM bounds; record the selected spacing, RMSF FWHM and grid size.

## Verify and report

Read `run_summary.json` and `run_manifest.json` first, then check the artifacts appropriate to their status. Verify `burst_sync_rm_summary.csv`, `selected_bursts.csv`, `time_sample_selection.csv`, `leave_one_burst_out.csv`, and `burst_sync_rm.png` against the recorded selection and counts.

A run with eligible components also writes `burst_sync_rm_curves.npz`; completed null trials add `offpulse_null_maxima.npz` and `offpulse_pool_indices.npz`. A `no_eligible_components` result contains status summaries, selection tables, and an explanatory plot, with `artifacts.curves` set to null. Apply this status-specific artifact contract during verification.

- `robust_both_methods` records empirical p-values at or below 0.01 for both methods and peak agreement within one RMSF in the summary's primary window.
- `marginal_both_methods` records consistent peaks with both p-values at or below 0.05.
- One-method detections and `both_methods_peak_disagreement` retain their recorded method and peak limitations.
- `no_robust_detection` describes the completed tests under the declared settings.
- `null_not_run` records missing null calibration.
- `no_eligible_components` records that selection retained no usable components; inspect the reasons and original NPOL before interpretation.

`both_methods` identifies the two statistics in a status name. Read the full status for detection and peak-agreement outcomes, and report contributing-component counts separately. Interpret leave-one-component-out stability when enough components remain; a header-only leave-one-out table is expected when every selected sample comes from one component.
