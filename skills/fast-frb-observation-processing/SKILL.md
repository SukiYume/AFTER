---
name: fast-frb-observation-processing
description: "Install, validate, or run AFTER, the post-search FAST FRB pipeline: extract 2-decimal TOAs from search figures, check overlaps, cut raw FITS, calibrate Stokes I/Q/U/V, launch semi-auto burst detection for human review, measure flux/fluence/DM/RM/polarization, combine multiple bursts to measure a common RM with after.burst_sync_rm, and build HTML dashboards. Use when processing FAST FRB data end-to-end, running any single stage or resuming from any stage, running multi-burst joint/sync RM searches, checking AFTER products, or installing/validating AFTER."
---

# AFTER FAST FRB Observation Processing

AFTER measures fast radio bursts in FAST data once a search has found them. Run the full pipeline, a single stage, or any stage onward, as requested:

```text
1. Cut        raw FITS + confirmed TOAs -> cut H5
2. Calibrate  cut H5 -> *_cal.h5 (Stokes I/Q/U/V in Jy)
3. Detect     *_cal.h5 -> H5 attrs["bursts"], reviewed by the user
4. Analyze    labeled *_cal.h5 -> burst_results.csv, analysis_manifest.json, plots
5. Dashboard  burst_results.csv -> burst_dashboard.html
Optional      labeled npol=4 *_cal.h5 -> one RM shared by several bursts (after.burst_sync_rm)
```

Read a reference when its topic comes up:

- [01-data-and-results.md](references/01-data-and-results.md): input table formats, H5 and CSV contents, units, and the meaning of each measurement status.
- [02-reruns-and-recovery.md](references/02-reruns-and-recovery.md): what to rebuild after a change, what each stage skips, and recovery from failures.
- [03-common-rm.md](references/03-common-rm.md): the common-RM method, options, products, and statuses.
- [04-installation.md](references/04-installation.md): installing or validating AFTER and this skill.

Placeholders in the commands:

- `<skill-dir>` is the folder of this file; on a remote host it is `skills/fast-frb-observation-processing` in that checkout.
- `<tables>`, `<cut-root>`, `<cal-root>`, `<detections>`, `<analysis>`, and `<joint-rm>` are the output folders. When the user names none, propose one run folder that holds them as `tables/`, `cut/`, `cal/`, `detections/`, `analysis/`, and `joint_rm/`. All but `<tables>` keep their products in `<FRB>/<date>/`.

## Acceptance

Each stage reads the product of the one before, so a stage has to pass before the next one starts, and a run that begins in the middle checks the product it starts from. A stage passes when its checker exits 0 and the settings the checker prints match the request:

```bash
python <skill-dir>/scripts/check_products.py cut <cut-root>/<FRB>/<date>
python <skill-dir>/scripts/check_products.py cal <cal-root>/<FRB>/<date> --cut-dir <cut-root>/<FRB>/<date>
python <skill-dir>/scripts/check_products.py det <cal-root>/<FRB>/<date> --det-dir <detections>/<FRB>/<date>
python <skill-dir>/scripts/check_products.py analysis <analysis>/<FRB>/<date> --cal-dir <cal-root>/<FRB>/<date>
```

`--cut-dir`, `--det-dir`, and `--cal-dir` are optional; leave one out when that directory is not at hand.

A checker cannot judge these points, so look at them yourself:

- **Cut:** the number of cuts equals the number of confirmed TOAs.
- **Calibrate:** for `npol=4`, each `*_noise_cal_diagnostic.png` shows clean square waves in panels A and B that stay aligned across the time blocks of panel C.
- **Detect:** after `--mode auto`, the boxes in `plots/*_det.png` sit on bursts. The user's review settles this in `semi-auto`.
- **Analyze:** the per-burst plots support every detection you report and explain the `failed` and `invalid` rows and the `ok` rows with extreme uncertainties, such as `dm_err` above `dm_range` or `bandwidth_gauss_err` far above `bandwidth`.
- **Dashboard:** the opened page shows its figures and tables correctly.

The final report gives source, date, beam, completed stages, output paths, file and burst counts, the counts of `properties_status`, `dm_status`, and `rm_status`, warnings, and anything that waits for the user. A header-only CSV with `status="no_bursts"` is a completed zero-burst result.

## Boundaries

- **DM, RA/DEC, and TOAs are the source's own.** Take them from the user, a catalog row of this source, or the attributes of existing cut or calibrated H5 files. A placeholder value gives wrong dedispersion or flux without raising an error. Ask when a value is missing or two sources of it disagree.
- **The user decides four things; report what you found and wait:**
  - the scan, when the raw directory holds several. Its prefix goes into `raw_prefix` of the event table, because the cutter otherwise treats the files of all scans as one observation;
  - TOAs that are too close, outside the observation, or missing from a figure name. The user can merge bursts under one TOA, drop duplicates, or set `start_sample` in the event table;
  - the burst regions, which the user reviews in `semi-auto`. Run `--mode auto` only on explicit request;
  - overwriting or deleting existing products, which can lose cuts and reviewed labels. Name the paths and what they lose, as listed in [Skipping and Overwriting](references/02-reruns-and-recovery.md#skipping-and-overwriting).
- **Existing files stay.** Changed settings get a new directory, the user's catalogs stay unchanged, and a TOA list the user has edited is only checked, because collecting again overwrites the edits.

## Setup

- **Repository root:** the path the user gives, then `DATA_PROCESSING_ROOT`, then the current directory when it holds `after/`, `batch_processing/`, `gain_para.csv`, `highcal_20201014_psr_tny.npz`, and `models/best_model_yolo11n_ema.pth`. Run every AFTER command from this root in the target Python environment, for example through `conda run -n <env> ...` on Windows.
- **Helper scripts:** `check_raw.py` and `check_products.py` need the processing environment, while `collect_toas.py` and `drop_detection_keys.py` need only the standard library.
- **Hosts:** stages 1 and 2 run where the raw data are. The review needs a display, so transfer `<cal-root>/<FRB>/<date>` to the user's machine and run stages 3–5 there. With `--mode auto`, stages 3–5 can stay on the remote host.
- **Output directories:** pass `--output-dir` explicitly, because detection and analysis otherwise write inside the calibrated directory.
- **Inputs:** look in the files, the catalogs, and the H5 and FITS metadata first. Ask for everything still missing for the requested stages in one message, and name in it the defaults you will use. The further options that `--help` lists, such as crops, RFI modes, and the RM time gate, change the measurements, so set them only on request.

| Stage | Must come from the source or the user | Defaults |
|---|---|---|
| Cut | Raw path, source name, date, beam, DM, and TOAs or search figures; also the TOA zero point and reference frequency when they are not the scan start and the highest frequency | `--segment-length 65536`, `--workers 8` |
| Calibrate | RA/DEC, and a `*_0001.fits` of the same beam, which cutting copies beside the cuts | `--noise-period-s 0.2`, automatic down-sampling, FFT RFI flagging |
| Detect | | `--mode semi-auto`, `--conf 0.25`, `--max-horizontal-aspect 3.0` |
| Analyze | | `--dm-range 5 --dm-step 0.1 --rm-min -1000 --rm-max 1000 --seed 42`, with a wider RM range when a high \|RM\| is expected. The CLI falls back to `--dm-range 10` and RM ±50000 when they are omitted |
| Dashboard | Reference DM, from an earlier stage or H5 `attrs["dm"]` | `--top-n 10` |
| Common RM | RM range of the science case | `--n-null 1000`, `--min-time-snr 7`, `--min-peak-snr 7` |

## Stage 1: Cut

On the raw-data host, list the scans of a beam and any missing file indices, and read the `TBIN`, `NPOL`, `NCHAN`, and duration that later commands take. `--toa-list` also checks that given TOAs lie inside the observation:

```bash
python <skill-dir>/scripts/check_raw.py <raw-dir> --beam <n> [--raw-prefix <prefix>] [--toa-list <toa-list>]
```

Collect TOAs from search figures, or check a finished TOA list or event table:

```bash
python <skill-dir>/scripts/collect_toas.py <figure-dir> <tables>/<FRB>_<date>_toas.txt --tbin <TBIN> --segment-length <samples> --duration <duration>
python <skill-dir>/scripts/collect_toas.py --check <toa-or-burst-file> --tbin <TBIN> --segment-length <samples> --duration <duration>
```

Collecting takes the seconds after the last `-` of each `.jpg` or `.png` name, keeps **two decimals**, writes `<toa> <figure name>` in time order, and reports figures without a TOA, TOAs outside the observation, and neighbors closer than one cut window (`segment_length × TBIN`). `--check` exits 1 while cuts overlap or a TOA lies outside the observation. Cut when the collection reports nothing or `--check` exits 0.

Write the event table `<tables>/<FRB>_Burst.txt` in the [event-table format](references/01-data-and-results.md#event-table), then cut:

```bash
python batch_processing/batch_cut_burst_data.py --burst-txt <tables>/<FRB>_Burst.txt --output-root <cut-root>/<FRB> --save-frb-name <FRB> --segment-length <samples> --workers 8
```

For several sources in one table, use `--by-source` with `--output-root <cut-root>` in place of `--save-frb-name`; `--dry-run` shows the groups and raw files without writing.

## Stage 2: Calibrate

The [source table](references/01-data-and-results.md#source-table) needs a row `FRB_name DM RA DEC` for the source. Look for an existing one first, such as `batch_processing/h5_calibration_dm_file.txt` in the user's checkout.

```bash
python batch_processing/batch_calibration.py --root-dir <cut-root> --cal-root <cal-root> --dm-file <tables>/h5_calibration_dm_file.txt --cal-npz highcal_20201014_psr_tny.npz --noise-period-s 0.2 --only <FRB> --workers 8
```

The command covers every date under `<cut-root>/<FRB>`.

The saved resolution limits what later stages can measure. Automatic down-sampling saves 49.152 us, 4096-channel data at `(8, 8)`, which gives 0.393 ms and 512 channels. A channel of width `Δν` at frequency `ν` (Hz) scales linear polarization by `sin(x)/x` with `x = 2·RM·c²·Δν/ν³` rad: with 512 channels at 1000 MHz, 0.9 near |RM| = 4500 rad m^-2 and 0.5 near 10800 rad m^-2. When `npol=4` data may exceed 4500, propose a smaller `--down-freq`. Use `--down-time 1` when the raw-time peak flux is needed.

## Stage 3: Detect and Review

Give the user this command on a single line and wait until they say the review is done:

```bash
python -m after.burst_detect --mode semi-auto --cal-dir <cal-root>/<FRB>/<date> --model-path models/best_model_yolo11n_ema.pth --output-dir <detections>/<FRB>/<date>
```

The window shows its keys; add that closing it accepts the current boxes. The same command resumes an interrupted review. To review some files again, drop their keys first:

```bash
python <skill-dir>/scripts/drop_detection_keys.py <detections>/<FRB>/<date>/detections.json <key-or-substring> ...
```

## Stage 4: Analyze

```bash
python -m after.burst_analysis --cal-dir <cal-root>/<FRB>/<date> --output-dir <analysis>/<FRB>/<date> --dm-range 5 --dm-step 0.1 --rm-min -1000 --rm-max 1000 --seed 42
```

`npol=2` data give no RM or polarization, and the RM bounds are ignored. H5 files labeled outside `burst_detect` lack the `burst_rfi_*` products: `check_products.py det` reports that, and the analysis still accepts them. Read the result columns with the [status definitions](references/01-data-and-results.md#analysis-products-and-statuses).

## Stage 5: Dashboard

```bash
python -m after.burst_dashboard --csv <analysis>/<FRB>/<date>/burst_results.csv --output <analysis>/<FRB>/<date>/burst_dashboard.html --analysis-dir <analysis>/<FRB>/<date> --source <FRB> --date <date> --reference-dm <DM> --top-n 10
```

An old CSV without a manifest and the three status columns cannot pass `check_products.py analysis`; build the dashboard directly and report which RM field decided its reliability. To apply the competing-peak criterion to results without `rm_contrast`, rerun stage 4 from the labeled H5 files.

## Common RM of Several Bursts

`after.burst_sync_rm` searches for one RM shared by labeled `npol=4` bursts, such as weak bursts or bursts of several epochs, and tests it against off-pulse trials. It reads `attrs["bursts"]` from the calibrated H5 files and needs no stage 4.

```bash
python -m after.burst_sync_rm --cal-dir <cal-root>/<FRB>/<date> --output-dir <joint-rm>/<FRB>/<date> --rm-min -1000 --rm-max 1000 --n-null 1000
```

`--output-dir` must not exist yet. Fix the RM range from the science case before looking at a result, because the whole range is searched blind and enters the false-alarm probability; the channel-width limit of stage 2 applies here too. `--recursive` covers several dates below `--cal-dir`, and `--file-list <txt>` selects H5 files.

Read `summary.json` and look at `burst_sync_rm.png`, then report the peak RM, its robust z, the empirical p, the number of contributing components and samples, and the status. `detected` means p ≤ 0.05 with the peak inside the range.
