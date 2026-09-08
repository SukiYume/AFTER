# Test suite

The test suite covers these production modules and workflows:

- `test_calibration*.py` and `test_batch_calibration.py`: two/four-product calibration, noise-diode folding, provenance, downsampling, and output reuse.
- `test_cut_*.py`, `test_fits_to_h5.py`, `test_batch_cut_burst_data.py`, and `test_obs_metadata.py`: raw-data selection, cut boundaries, legacy filenames, H5 conversion, and observation summaries.
- `test_burst_detect.py`, `test_burst_analysis.py`, `test_burst_properties.py`, `test_burst_dm.py`, `test_burst_pol.py`, and `test_rfi.py`: detection and single-burst analysis.
- `test_burst_sync_rm.py`: end-to-end synchronized-RM products and failure modes.
- `test_burst_dashboard.py`: user-visible dashboard output.

Run the full suite from the repository root:

```bash
python -m pytest -q
```

For an optional coverage report, install the coverage plugin and run:

```bash
python -m pip install pytest-cov
python -m pytest -q --cov=after --cov=batch_processing --cov-report=term-missing:skip-covered
```

Build synthetic expectations independently of production constants and assert public outputs or error contracts. Keep the scientific transformation under test real; plotting, GPU/model imports, and expensive I/O can be patched to isolate it.
