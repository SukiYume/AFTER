---
name: fast-frb-observation-processing
description: "Install, validate, or run AFTER, the post-search FAST FRB pipeline: extract 2-decimal TOAs from search figures, check overlaps, cut raw FITS, calibrate Stokes I/Q/U/V, launch semi-auto burst detection for human review, measure flux/fluence/DM/RM/polarization, combine multiple bursts to measure a common RM with after.burst_sync_rm, and build HTML dashboards. Use when processing FAST FRB data end-to-end, running any single stage or resuming from any stage, running multi-burst joint/sync RM searches, checking AFTER products, or installing/validating AFTER."
---

# AFTER FAST FRB Observation Processing

AFTER runs in five standard stages, plus an optional multi-burst common-RM module (`after.burst_sync_rm`). Run the full pipeline, any single stage, or from any stage onward as requested.

```text
1. TOAs & Cut (raw FITS -> cut H5)
2. Calibrate (cut H5 -> *_cal.h5)
3. Detect & Review (*_cal.h5 -> H5 attrs["bursts"], user runs semi-auto)
4. Analyze (labeled *_cal.h5 -> burst_results.csv + analysis_manifest.json + plots)
5. Dashboard (burst_results.csv -> burst_dashboard.html)
Optional: Sync RM (labeled npol=4 *_cal.h5 -> joint multi-burst RM via after.burst_sync_rm)
```

Helper scripts live in `<skill-dir>/scripts/` beside this file (`<skill-dir>` is this skill's directory; on a remote host use `skills/fast-frb-observation-processing` inside that checkout). Run `check_raw.py` and `check_products.py` with the processing environment's Python; `collect_toas.py` and `drop_detection_keys.py` need only the standard library.

## 1. Before Starting: Scope, Environment, and Missing Information

### Locate AFTER and Python

1. Resolve the AFTER repository root in order: explicitly supplied path -> `DATA_PROCESSING_ROOT` -> current directory containing `after/cut_burst_data.py`, `after/calibration.py`, `after/burst_detect.py`, `after/burst_analysis.py`, `gain_para.csv`, `highcal_20201014_psr_tny.npz`, and `models/best_model_yolo11n_ema.pth`.
2. Run every AFTER command from the repository root inside the target Python environment (on Windows Conda, activate the env or use `conda run -n <env> ...`).
3. When raw data live on another host, run stages 1–2 there. For interactive `semi-auto` review (stage 3), transfer the calibrated H5 directory to the user's machine and run stages 3–5 there; when the user requests headless `--mode auto` on the remote host, stages 3–5 stay on that host.
4. For installation or validation requests, follow [references/installation.md](references/installation.md).

### Pick the Entry Stage and Ask Once for Missing Info

Inspect existing files, catalogs, and H5/FITS metadata yourself before asking. Only ask for information needed by the stages actually requested, and bundle all missing items into **one concise message**.

| Stage | Input | Must match the source/observation (never use generic defaults) | Optional settings (may use defaults if user confirms) |
|---|---|---|---|
| 1. Cut | Raw FITS + search figures or TOA list | Source name, date, beam, raw path, **DM**, TOAs (or figure dir) + TOA zero point/ref freq if not standard | `--segment-length` (batch default `65536`; single-obs `4096`), `--workers` (`8`) |
| 2. Calibrate | Cut H5 + matching `*_0001.fits` | Source name, **RA/DEC** (must match source; check user catalogs or local `reference/h5_calibration_dm_file.txt` read-only first) | `--noise-period-s` (`0.2`), `--down-time`/`--down-freq` (omitted = auto `(8, 8)` for 49.152 us / 4096 ch), RFI (`FFT` default) |
| 3. Detect | Calibrated H5 | Calibrated directory path | `--mode` (`semi-auto` default), `--conf` (`0.25`), `--max-horizontal-aspect` (`3.0`), model (`models/best_model_yolo11n_ema.pth`) |
| 4. Analyze | Labeled calibrated H5 | Calibrated directory path | `--dm-range` (`5`; CLI default `10`), `--dm-step` (`0.1`), `--rm-min`/`--rm-max` (`-1000..1000` for `npol=4`, or wider if high \|RM\| is expected; CLI default `±50000`), `--seed` (`42`) |
| 5. Dashboard | `burst_results.csv` | CSV path; carry `source`, `date`, and `--reference-dm` from prior stage or H5 `attrs["dm"]` (`burst_dashboard.py` infers only source/date from non-empty CSV, not DM) | `--rm-significance-threshold` (`5`), `--top-n` (`10`) |
| Optional: Sync RM | Labeled `npol=4` calibrated H5s | Calibrated dir (and `--recursive` or `--file-list` if multi-date/subset), new `--output-dir`, science `--rm-min`/`--rm-max` and any pre-declared `--test-window` | `--n-null` (`1000`), `--min-time-snr` (`5`), `--min-peak-snr` (`5`), `--curve-weighting` (`equal`), `--load-workers` (`1`) |

**Defaults rule:** When the user says "use defaults", apply the defaults listed in the last column above (for Stage 4 `npol=4`, use `--dm-range 5 --dm-step 0.1 --rm-min -1000 --rm-max 1000` unless the source is known to have higher |RM|). Never invent or apply a generic default for **RA/DEC** or **DM** — they must match the actual source (from the user, a verified catalog row, or existing cut/cal H5 attributes; confirm once if a local catalog DM differs or is ambiguous).

**Default run layout:** If the user does not specify output directories, ask or propose one `<run-root>` (e.g., beside the input workspace) with `<run-root>/tables`, `<run-root>/cut/<FRB>/<date>`, `<run-root>/cal/<FRB>/<date>`, `<run-root>/detections/<FRB>/<date>`, and `<run-root>/analysis/<FRB>/<date>`. Always pass `--output-dir` explicitly so downstream stages share the same layout. Never overwrite user catalogs already on disk unless asked.

**Load references only when needed:**
- [references/data-and-results.md](references/data-and-results.md): table column formats (`Burst.txt`, source table), H5/CSV contracts, and analysis measurement statuses.
- [references/reruns-and-recovery.md](references/reruns-and-recovery.md): rerunning with changed parameters, `--overwrite` scope, or recovering failed stages.
- [references/common-rm.md](references/common-rm.md): running a common-RM search (`after.burst_sync_rm`).
- [references/installation.md](references/installation.md): installing or validating AFTER and this skill.

## 2. Stage 1 — Extract TOAs, Confirm Non-Overlap, and Cut

### 2.1 Preflight Raw FITS

Run once on the raw data host to get `TBIN`, `NPOL`, `NCHAN`, scan prefix, and check scan continuity:

```bash
python <skill-dir>/scripts/check_raw.py <raw-dir> --beam <n> [--raw-prefix <prefix>] [--toa-list <toa-list>]
```

Pass `--toa-list` if the user already provided a TOA file so `check_raw.py` verifies `0 <= toa < duration` in the same pass. If multiple scans exist in `<raw-dir>`, confirm `--raw-prefix` with the user and include `raw_prefix` in the event table. Reuse `TBIN`, `NPOL`, `NCHAN`, and observation duration in later steps without re-reading raw headers.

### 2.2 Collect TOAs from Search Figures and Pause for Human Adjustment

Skip this step if the user already gave a finalized TOA file or `Burst.txt` (jump straight to step 2.3).

```bash
python <skill-dir>/scripts/collect_toas.py <figure-dir> <tables>/<FRB>_<date>_toas.txt --tbin <TBIN> --segment-length <samples> --duration <duration>
```

`collect_toas.py` extracts the seconds after the last `-` of each `.jpg`/`.png`, rounds each TOA to **2 decimal places**, sorts by time, writes `<toa> <figure_name>`, and reports any skipped figures, out-of-range TOAs, and adjacent TOAs closer than one cut window (`segment_length * TBIN`).

If close pairs, out-of-range TOAs, or skipped figures are reported, **report them to the user and pause** so the user can edit the TOA txt file (e.g., merge close bursts into one TOA, drop duplicates, or specify `start_sample` in the event table). If zero issues are reported, proceed directly to step 2.3 without pausing or repeating `--check`.

### 2.3 Re-confirm No Overlaps, Build Event Table, and Cut

After human edits, or when the user supplied an existing TOA/`Burst.txt` file, confirm zero overlapping or out-of-range cuts:

```bash
python <skill-dir>/scripts/collect_toas.py --check <toa-or-burst-file> --tbin <TBIN> --segment-length <samples> --duration <duration>
```

If overlaps or out-of-range TOAs remain, report them and wait for adjustment. Once clean, read [references/data-and-results.md](references/data-and-results.md) for the exact event-table column format and optional header columns (`base` has no leading `/`; `beam` is an integer like `1` for `M01`), write `<tables>/<FRB>_Burst.txt`, and cut:

```bash
python batch_processing/batch_cut_burst_data.py --burst-txt <tables>/<FRB>_Burst.txt --output-root <cut-root>/<FRB> --save-frb-name <FRB> --segment-length <samples> --workers 8
```

Use `--by-source` (with `--output-root <cut-root>`) instead of `--save-frb-name` when one table holds multiple sources; add `--dry-run` first only for multi-source or complex tables.

**Check once after cutting:**

```bash
python <skill-dir>/scripts/check_products.py cut <cut-root>/<FRB>/<date>
```

Confirm cut count matches the TOA list and DM/beam/length match the request.

## 3. Stage 2 — Calibrate

Ensure `<tables>/h5_calibration_dm_file.txt` has a row matching the source (`FRB_name DM RA DEC`, plus optional `date_start date_end target_time_reso_ms`; see [references/data-and-results.md](references/data-and-results.md)). Confirm any custom `--cal-npz` path exists before running.

**Frequency resolution note for RM:** Default saved resolution is `(8, 8)` (0.393 ms, 512 ch for standard 49.152 us / 4096 ch data). For 4-pol observations expecting |RM| > 4500 rad m^-2, propose finer `--down-freq` (above ~10800 rad m^-2, 512 ch loses >50% linear polarization at 1000 MHz). Use `--down-time 1` when raw-time peak flux is needed.

Run batch calibration (note: `batch_calibration.py` processes all dates under `<cut-root>/<FRB>` and skips existing `*_cal.h5`):

```bash
python batch_processing/batch_calibration.py --root-dir <cut-root> --cal-root <cal-root> --dm-file <tables>/h5_calibration_dm_file.txt --cal-npz highcal_20201014_psr_tny.npz --noise-period-s 0.2 --only <FRB> --workers 8
```

Add `--down-time`, `--down-freq`, `--time-crop-samples`, `--target-time-reso-ms`, `--output-time-samples`, or `--no-rfi-fft` only when requested.

**Check once after calibration:**

```bash
python <skill-dir>/scripts/check_products.py cal <cal-root>/<FRB>/<date> --cut-dir <cut-root>/<FRB>/<date>
```

For `npol=4`, also inspect the generated `*_noise_cal_diagnostic.png` once (clean square waves in A/B, stable phase in C). If calibration ran on a remote host, transfer `<cal-root>/<FRB>/<date>` to the user's machine before stage 3.

## 4. Stage 3 — Burst Detection and Human Review

**Standard path (`semi-auto`):** Interactive review runs on the user's machine. Give the user **one single-line command** ready to copy-paste and **pause until the user confirms review is done**:

```bash
python -m after.burst_detect --mode semi-auto --cal-dir <cal-root>/<FRB>/<date> --model-path models/best_model_yolo11n_ema.pth --output-dir <detections>/<FRB>/<date>
```

Remind the user briefly of window keys only if helpful: `Enter` accept, left-drag redraw (clears model boxes on first drag), right-click undo, `x` mark empty, `q`/`Esc` save progress and quit.

**Optional unattended path (`auto`) / partial re-review:** Run `--mode auto` only when the user explicitly requests automatic detection. To re-review specific files later without redoing all files, drop their keys from `detections.json` and give the user the same `semi-auto` command above:

```bash
python <skill-dir>/scripts/drop_detection_keys.py <detections>/<FRB>/<date>/detections.json <key-or-substring> ...
```

**Check once after detection/review finishes:**

```bash
python <skill-dir>/scripts/check_products.py det <cal-root>/<FRB>/<date> --det-dir <detections>/<FRB>/<date>
```

Do not re-inspect individual `plots/*_det.png` files that the user just reviewed in `semi-auto` unless the user asks or `check_products.py det` reports a problem.

## 5. Stage 4 — Burst Analysis

When starting directly at Stage 4 without having run Stage 3 in this session, run `check_products.py det <cal-root>/<FRB>/<date>` once first to confirm `attrs["bursts"]` and read `npol` and `dm` (note: H5s labeled outside `burst_detect` without `burst_rfi_*` are still accepted by `burst_analysis.py`).

Run `after.burst_analysis` with the confirmed DM and RM bounds (`--rm-min`/`--rm-max` are ignored for `npol=2`; for `npol=4`, use `-1000..1000` by default or the requested science range):

```bash
python -m after.burst_analysis --cal-dir <cal-root>/<FRB>/<date> --output-dir <analysis>/<FRB>/<date> --dm-range 5 --dm-step 0.1 --rm-min -1000 --rm-max 1000 --seed 42
```

Add `--target-down-time` / `--target-down-freq` (integer multiples of saved factors) or `--rfi-pixel-mask` only when requested.

**Check once after analysis:**

```bash
python <skill-dir>/scripts/check_products.py analysis <analysis>/<FRB>/<date> --cal-dir <cal-root>/<FRB>/<date>
```

Use the status counts and `burst_results.csv` to summarize results (see [references/data-and-results.md](references/data-and-results.md) for status definitions). Inspect per-burst diagnostic PNGs when interpreting detections, diagnosing `failed`/`invalid` rows, or investigating `ok` rows with extreme uncertainties (e.g., `dm_err > dm_range` flagged by `check_products.py analysis` or `bandwidth_gauss_err >> bandwidth`). An all-empty accepted set produces a header-only CSV with `status="no_bursts"` — treat it as a completed zero-burst result.

## 6. Stage 5 — Observation Dashboard and Final Report

`after.burst_dashboard` validates `analysis_manifest.json` automatically; no separate manifest check is needed unless running dashboard-only on unchecked results (in which case run `check_products.py analysis` once first).

```bash
python -m after.burst_dashboard --csv <analysis>/<FRB>/<date>/burst_results.csv --output <analysis>/<FRB>/<date>/burst_dashboard.html --analysis-dir <analysis>/<FRB>/<date> --source <FRB> --date <date> --reference-dm <DM> --rm-significance-threshold 5 --top-n 10
```

Confirm the HTML file exists and is non-empty, then deliver a concise report covering: source/date/beam, stages completed, output paths, burst/file counts and measurement statuses (`properties_status`, `dm_status`, `rm_status`), any warnings or `failed`/`invalid` rows, and the next action if paused at a human gate.

## 7. Optional — Multi-Burst Common RM (`after.burst_sync_rm`)

Use `after.burst_sync_rm` when combining multiple labeled `npol=4` bursts (e.g., weak individual bursts or multi-epoch bursts) to search for a shared RM with off-pulse empirical false-alarm tests. It reads `attrs["bursts"]` directly from calibrated H5 files and does not require `burst_analysis`.

```bash
python -m after.burst_sync_rm --cal-dir <cal-root>/<FRB>/<date> --output-dir <run-root>/joint_rm/<FRB>/<date> --rm-min -1000 --rm-max 1000 --test-window full:-1000:1000 --n-null 1000
```

- `--output-dir` must not already exist. Add `--recursive` when spanning multiple date directories under `<cal-root>/<FRB>`, or pass `--file-list <txt>` (one H5 path per line) to select specific files; add `--load-workers 4` for large batches and `--run-label <label>` to tag the outputs.
- Set `--rm-min`/`--rm-max` for the science case (CLI default is `±50000`; confirm RM range if unknown) and declare all `--test-window NAME:LOW:HIGH` windows before inspecting results. Check the Stage 2 channel-width depolarization note if `|RM| > 4500 rad m^-2` at 512 saved channels.
- Two-product (`npol=2`) files are skipped automatically with a recorded reason.
- **Verify and report:** read `run_summary.json` (and `run_manifest.json` if needed) and inspect `burst_sync_rm.png`. Report both PA-independent statistics (`time_pa_power` and `linear_degree_stack`), peak RMs, empirical p-values per window, contributing burst/sample counts, leave-one-out stability (`leave_one_burst_out.csv`), and the full summary status. See [references/common-rm.md](references/common-rm.md) for status definitions, expected artifacts, and advanced selection/weighting options.
