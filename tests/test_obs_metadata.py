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


def test_obs_json_preserves_observation_identity_and_exposure(tmp_path):
    for index in range(2):
        with h5py.File(tmp_path / f"burst-M01-{index}.h5", "w") as handle:
            handle.attrs.update(
                obs_start_mjd=60000.0,
                beam=1,
                dm=100.0,
                time_reso=0.001,
                segment_length=16,
                npol=4,
                nchan=2,
                toa_sec=float(index),
                obs_duration_sec=3600.0,
                raw_file_count=559,
                obs_duration_method="file_count_first_header_last_file_corrected",
                raw_data_path="/raw/FRBTEST/20230225",
                raw_data_host="test-host",
                raw_first_file="M01_0001.fits",
                raw_last_file="M01_0559.fits",
                source_name="FRBTEST",
                observation_date="20230225",
            )
    result = json.loads(write_obs_info_json(tmp_path).read_text())
    assert result["obs_duration_sec"] == 3600.0
    assert result["raw_file_count"] == 559
    assert result["observation_date"] == "20230225"
    assert result["source_name"] == "FRBTEST"
    assert result["output_data_path"] == str(tmp_path.resolve())
    assert len(result["bursts"]) == 2


def test_regenerating_legacy_h5_summary_preserves_backfilled_exposure(tmp_path):
    with h5py.File(tmp_path / "burst-M01-1.h5", "w") as handle:
        handle.attrs.update(obs_start_mjd=60000.0, beam=1, toa_sec=1.0)
    path = write_obs_info_json(tmp_path)
    previous = json.loads(path.read_text())
    previous.update(obs_duration_sec=3600.0, raw_data_path="/raw/session")
    path.write_text(json.dumps(previous))
    result = json.loads(write_obs_info_json(tmp_path).read_text())
    assert result["obs_duration_sec"] == 3600.0
    assert result["raw_data_path"] == "/raw/session"
    with h5py.File(tmp_path / "burst-M01-1.h5", "r+") as handle:
        handle.attrs["obs_start_mjd"] = 60001.0
    assert (
        json.loads(write_obs_info_json(tmp_path).read_text())["obs_duration_sec"]
        is None
    )
