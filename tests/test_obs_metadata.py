import json

import h5py
import numpy as np
import pytest
from astropy.io import fits

from after.cut_burst_data import read_obs_info
from after.obs_metadata import write_obs_info_json


def test_observation_duration_corrects_short_last_file(tmp_path):
    for name, rows in [("M01_0001.fits", 4), ("M01_0002.fits", 2)]:
        primary = fits.PrimaryHDU()
        primary.header.update(STT_IMJD=60000, STT_SMJD=0, STT_OFFS=0.0)
        column = fits.Column(name="DAT_FREQ", format="2D", array=np.ones((rows, 2)))
        subint = fits.BinTableHDU.from_columns([column])
        subint.header.update(TBIN=0.001, NSBLK=8, NPOL=4, NCHAN=2)
        fits.HDUList([primary, subint]).writeto(tmp_path / name)
    info = read_obs_info(str(tmp_path), ["M01_0001.fits", "M01_0002.fits"])
    assert info["obs_duration_sec"] == pytest.approx(0.048)
    assert info["raw_file_count"] == 2
    assert info["raw_data_path"] == str(tmp_path.resolve())
    assert info["raw_last_file"] == "M01_0002.fits"
    assert read_obs_info(str(tmp_path), ["M01_0001.fits"])[
        "obs_duration_sec"
    ] == pytest.approx(0.032)


def _scan(beam=1, start=60000., duration=3600.):
    return dict(
        beam=beam, obs_start_mjd=start, obs_duration_sec=duration,
        obs_duration_method="file_count_first_header_last_file_corrected",
        raw_file_count=559, raw_data_path="/raw/FRBTEST/20230225",
        raw_data_host="test-host", raw_first_file=f"M{beam:02d}_0001.fits",
        raw_last_file=f"M{beam:02d}_0559.fits", raw_time_reso=0.001,
        raw_first_file_nsamp=8192, raw_last_file_nsamp=4096,
        raw_data_quality={},
    )


def _cut(path, start=60000., toa=1.):
    with h5py.File(path, "w") as handle:
        handle.attrs.update(
            obs_start_mjd=start, toa_sec=toa, start_sample=0, file_mjd=start,
            time_reso=.001, nchan=2, npol=4, segment_length=16,
            beam=1, dm=100., cut_signature="test-input-signature",
        )
        handle.create_dataset("data", data=np.zeros((16, 4, 2)))
        handle.create_dataset("freq", data=[1000., 1100.])


def test_obs_json_uses_explicit_scans_and_a_compact_burst_index(tmp_path):
    for index in range(2):
        _cut(tmp_path / f"burst-M01-{index}.h5", toa=float(index))
    result = json.loads(write_obs_info_json(tmp_path, [_scan()], "FRBTEST", "20230225").read_text())
    assert set(result) == {"source_name", "observation_date", "obs_start_mjd",
                           "obs_duration_sec", "observations", "bursts"}
    assert result["obs_duration_sec"] == 3600.
    assert result["observations"] == [_scan()]
    assert result["bursts"] == [
        {"file": f"burst-M01-{index}.h5", "toa_sec": float(index)} for index in range(2)
    ]


def test_summary_counts_simultaneous_beams_once_and_excludes_gaps(tmp_path):
    _cut(tmp_path / "a.h5")
    second_start = 60000. + 4000. / 86400
    _cut(tmp_path / "b.h5", start=second_start, toa=5.)
    scans = [_scan(), _scan(beam=2), _scan(start=second_start, duration=100.)]
    result = json.loads(write_obs_info_json(tmp_path, scans, "FRBTEST", "20230225").read_text())
    assert result["obs_duration_sec"] == pytest.approx(3700.)
    assert result["bursts"][1]["toa_sec"] == pytest.approx(4005.)
    assert len(result["observations"]) == 3


def test_summary_is_generated_from_current_inputs_without_backfill(tmp_path):
    _cut(tmp_path / "a.h5")
    (tmp_path / "obs_info.json").write_text('{"obs_duration_sec": 9999, "obsolete": true}')
    scan = _scan(duration=1800.)
    scan["raw_data_quality"] = {"missing_file_indices": [4]}
    path = write_obs_info_json(tmp_path, [scan], "FRBTEST", "20230225")
    result = json.loads(path.read_text())
    assert result["obs_duration_sec"] == 1800.
    assert result["observations"][0]["raw_data_quality"] == {"missing_file_indices": [4]}
    assert "obsolete" not in result


def test_summary_requires_explicit_observation_fields(tmp_path):
    _cut(tmp_path / "a.h5")
    scan = _scan()
    del scan["raw_first_file"]
    with pytest.raises(KeyError, match="raw_first_file"):
        write_obs_info_json(tmp_path, [scan], "FRBTEST", "20230225")
    assert not (tmp_path / "obs_info.json").exists()
