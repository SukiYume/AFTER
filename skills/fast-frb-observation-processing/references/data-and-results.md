# Data and result contracts

Use these checks when calibrating data or validating and interpreting analysis. The selected repository README supplies public schemas; inspect the active code when working with a legacy schema or parameter set.

## Coordinates, units, and input validity

- Cut H5 stores `(time, original_product, frequency)`. Calibrated H5 stores `(4, time, frequency)` in the order I/Q/U/V, with Stokes I in Jy.
- `freq` is in MHz. `TBIN`, `time_reso_raw`, `time_reso`, and `toa_sec` use seconds. `segment_length` uses raw samples. Burst-label bounds use indices in the **saved calibrated array**, with exclusive end indices.
- Cut `toa_sec` is relative to the raw observation start from `STT_IMJD + (STT_SMJD + STT_OFFS)/86400`. The dedispersion reference is the highest frequency in the supplied channel axis. Establish the upstream TOA zero point, reference frequency, and any barycentric conversion before use.
- `file_mjd` identifies sample zero of the saved product. A negative logical cut start is preserved with zero padding and an `n#########` filename token.
- `time_reso` already includes saved downsampling. Analysis uses this effective interval directly; target downsampling factors are relative to the raw input.
- Peak flux is in Jy. Fluence is the time integral of mean spectral flux density in the accepted, RFI-filtered burst band, in Jy ms: `sum(profile - noise_mean) * time_reso * 1000`. Record the band and saved resolution when comparing observations. Isotropic energy requires additional source-distance and spectral assumptions supplied for that separate task.
- DM uses pc cm^-3; RM uses rad m^-2. Search bounds and actual RM grid information belong in the run record.

Check array dimensions, finite positive frequencies, timing, beam, observation, and label bounds. Establish the original product count from the raw FITS `NPOL` or verified calibrated-H5 `npol`:

| Original products | Valid scientific path |
|---|---|
| `npol=2`, AA/BB | I, flux, fluence, width and DM. RM/polarization are `unavailable`. |
| `npol=4`, supported four-product input | I/Q/U/V, including RM/polarization when effective data permit. |
| Missing provenance in legacy H5 | Recover the original product count and supply it to the active consumer; the current legacy fallback is four products. |

Calibrated two-product files store four planes for compatibility: Q is the auto-power difference and U/V are placeholders. Use the I-only science path for these observations.

Current detection, analysis, and common-RM consumers read the lowercase H5 attribute `npol`; an uppercase `NPOL` alone leaves the four-product fallback active. For accepted legacy H5 with missing or conflicting lowercase metadata, establish the count from the original observation, make an isolated input copy, and write the verified integer to `attrs["npol"]` in that copy. Preserve its data, labels, and RFI products, and record the original file identity, evidence, and metadata change. Verify the corrected copy before processing. Resolve unknown product counts before invoking a path that would use the four-product fallback.

## Calibration checks

Record and compare the requested beam, RA/DEC, calibration FITS, NPZ, gain table, noise-diode period, RFI mode, saved resolution, and cropping. The nominal period is an observation input; the fold determines the phase and On/Off duty cycle.

Calibration defaults `down_time=None` and `down_freq=None` select plot-friendly saved resolution. Resolve the actual factors from the input resolution and requested measurement before accepting those defaults.

Verify `data`, `freq`, `rfi_mask`, `rfi_channel`, `gain`, and `gain_err`. Check `time_reso_raw`, `time_reso`, `down_time`, `down_freq`, `nchan_raw`, `nchan`, `npol`, `dm`, `beam`, `ra`, `dec`, `noise_period_s`, `calibration_beam`, `calibration_fits`, and `calibration_npz` against the run settings.

Check `calibration_signature` and `calibration_inputs` for source-H5 content, coordinates/beam, folded calibration and Tcal arrays, calibration assets, resolution/crops, RFI, and processing source. Use the rerun reference to decide which products remain reusable.

## Analysis gates and measurement scope

Require accepted H5 labels, valid array/index alignment, at least one usable channel in each requested burst band, and enough finite off-pulse samples to estimate a positive noise variance. Current intensity measurements require at least two finite background samples and a finite burst profile throughout its accepted interval. Review the amount and quality of background as part of the scientific assessment; the numerical minimum only establishes computability.

When a gate fails, retain the region with invalid status, NaN measurements, and a specific reason. A missing label list requires recovery. An accepted empty list records a reviewed file with zero retained regions.

Four-product analysis recalculates RFI from all I/Q/U/V planes; two-product analysis uses I. Stored calibration channels, stored detection channels, recalculated channels, and robust local channel masks form the final union. The default applies channel masks only; `--rfi-pixel-mask` explicitly enables the additional time-frequency masks. Detection-stage RFI uses I/V for four products and I for two products.

Intensity properties use the complete accepted time interval and accepted valid burst band. Individual RM/polarization use strong Stokes-I time samples selected by `--rm-peak-fraction` and `--rm-min-time-snr`, with optional `--rm-freq-min`/`--rm-freq-max`. Inspect `rm_time_indices`, `rm_time_sample_count`, and the RM frequency fields. Preserve sufficiently fine frequency resolution for both individual and joint high-|RM| searches.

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

Interpret individual-RM significance as peak contrast relative to the RM curve's robust scatter, with a current threshold of 5. The common-RM tool calibrates full-search false-alarm probabilities with off-pulse trials. Record `rm_search_min`, `rm_search_max`, `rm_grid_step`, `rm_grid_size`, `rm_rmsf_fwhm`, `rm_significance_threshold`, and the RM error/reason.

Interpret RM-corrected linear polarization and PA together with RM reliability. Base circular-polarization conclusions on the available Stokes products, calibration, selected time/frequency samples, S/N, and errors. The dashboard applies a reliable-RM condition to its combined polarization display; assess circular-polarization non-detection from its own measurement evidence.

## Run completion

`analysis_manifest.json` records current inputs and hashes, parameters, source digest, file/region counts, row counts, result-state counts, and CSV hash.

- `completed`: processing completed; inspect the per-measurement statuses, including any failed or invalid rows.
- `no_bursts`: every supplied H5 has an accepted empty label list. The current CSV contains headers and zero data rows.
- `running` or `failed`: retain that execution state and its reason. Resolve the incomplete run before interpreting or summarizing scientific measurements.

The CSV is invalidated when a new analysis run begins. Zero results write a fresh header-only table. The dashboard checks the manifest state and CSV hash when this current-format manifest accompanies `burst_results.csv`.
