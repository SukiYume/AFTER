import lzma

import h5py
import numpy as np
import pytest
from astropy.io import fits

from batch_processing import batch_cut_burst_data as batch_cut


def test_extended_catalog_separates_scans_windows_and_output_dates(tmp_path):
    path = tmp_path / "FRB_Burst.txt"
    path.write_text(
        "# TOAs use the selected scan start.\n"
        "base project name date beam dm time segment_length output_date raw_prefix start_sample\n"
        "data31 project raw 20200806 1 1200 1.024 4096 20200806_1 raw_tracking-M01 0\n"
        "data31 project raw 20200806 1 1200 2.048 8192 20200806_2 raw_tracking_1-M01 0\n"
    )
    rows = batch_cut.read_burst_txt(path)
    groups = batch_cut.group_burst_rows(rows, 65536)
    assert len(groups) == 2
    assert [r["segment_length"] for r in rows] == [4096, 8192]
    assert [r["output_date"] for r in rows] == ["20200806_1", "20200806_2"]
    assert [r["start_sample"] for r in rows] == [0, 0]


def test_plain_seven_column_catalog_keeps_default_window(tmp_path):
    path = tmp_path / "FRB_Burst.txt"
    path.write_text("data31 project raw 20200806 1 1200 2.00\n")
    rows = batch_cut.read_burst_txt(path)
    key = next(iter(batch_cut.group_burst_rows(rows, 65536)))
    assert key[6:8] == (65536, "20200806")


def test_raw_scan_selection_handles_compression_and_detects_missing_files(tmp_path):
    for name in (
        "raw_tracking-M01_0001.fits", "raw_tracking-M01_0001.fits.xz",
        "raw_tracking-M01_0002.fits.xz", "raw_tracking_1-M01_0001.fits",
        "raw_tracking-M02_0001.fits", "raw_tracking-M01_0004.fits.xz",
    ):
        (tmp_path / name).touch()
    assert batch_cut.find_file_list(tmp_path, 1, "raw_tracking-M01", 1, 2) == [
        "raw_tracking-M01_0001.fits", "raw_tracking-M01_0002.fits.xz",
    ]
    with pytest.raises(ValueError, match="missing indices \\[3\\]"):
        batch_cut.find_file_list(tmp_path, 1, "raw_tracking-M01")


def test_compressed_calibration_copy_is_plain_fits(tmp_path):
    source = tmp_path / "raw-M01_0001.fits.xz"
    payload = b"SIMPLE  =                    T" + bytes(2850)
    source.write_bytes(lzma.compress(payload))
    output = tmp_path / "cut"
    output.mkdir()
    target = batch_cut.copy_calibration_fits(source, output)
    assert target.name == "raw-M01_0001.fits"
    assert target.read_bytes() == payload
    assert not list(output.glob("*.tmp"))


def test_run_group_uses_selected_scan_and_catalog_window(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    raw = tmp_path / "project" / "raw" / "20200806"
    raw.mkdir(parents=True)
    for name in ("raw_tracking-M01_0001.fits", "raw_tracking_1-M01_0001.fits"):
        (raw / name).write_bytes(name.encode())
    base = tmp_path.as_posix()
    if tmp_path.drive:
        base = base[len(tmp_path.drive):]
    base = base.lstrip("/")
    row = dict(base=base, project="project", name="raw", date="20200806", beam=1,
               dm=1200.0, time=2.048, segment_length=8192, output_date="20200806_2",
               raw_prefix="raw_tracking_1-M01", start_sample=0, raw_start_mjd=59067.5)
    key = tuple(row[k] for k in ("base", "project", "name", "date", "beam", "dm"))
    calls = []
    monkeypatch.setattr(batch_cut, "read_obs_info", lambda *args: {"start_mjd": 59067.5, "freq": [1000], "time_reso": 0.0005})
    monkeypatch.setattr(batch_cut, "calc_dispersion_shift", lambda *args: ([0], 0))
    monkeypatch.setattr(batch_cut, "cut_one_burst", lambda *args: calls.append(args))
    monkeypatch.setattr(batch_cut, "observation_record", lambda info, beam: {"beam": beam})
    output = tmp_path / "output"
    result = batch_cut.run_group((key, [row], output, "FRB190520", 65536, 1, False, True))
    assert result == ("20200806_2", 1, {"beam": 1})
    assert calls[0][2] == ["raw_tracking_1-M01_0001.fits"]
    assert calls[0][8:] == (8192, "FRB190520", "20200806_2", 1, 0, None)
    assert (output / "20200806_2" / "raw_tracking_1-M01_0001.fits").is_file()
    assert not (output / "20200806").exists()


def test_dry_run_validates_paths_without_clearing_outputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    raw = tmp_path / "project" / "raw" / "20200806"
    raw.mkdir(parents=True)
    (raw / "raw-M01_0001.fits").touch()
    base = tmp_path.as_posix()[len(tmp_path.drive):].lstrip("/")
    row = dict(base=base, project="project", name="raw", date="20200806", beam=1, dm=1200.0, time=2.0)
    key = tuple(row[k] for k in ("base", "project", "name", "date", "beam", "dm"))
    output = tmp_path / "output"
    existing = output / "20200806" / "FRB190520-20200806-M01-old.h5"
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"existing data")
    batch_cut.run_group((key, [row], output, "FRB190520", 4096, 1, True, True), dry_run=True)
    assert existing.read_bytes() == b"existing data"


@pytest.mark.parametrize("merged_origin", [False, True])
def test_real_cut_crosses_plain_and_xz_fits_with_exact_sample_window(tmp_path, monkeypatch, merged_origin):
    monkeypatch.chdir(tmp_path)
    raw = tmp_path / "project" / "raw" / "20200806"
    raw.mkdir(parents=True)
    all_data = np.arange(32 * 4 * 8, dtype=np.uint8).reshape(32, 4, 8)
    for index in (1, 2):
        values = all_data[(index - 1) * 16:index * 16]
        table = fits.BinTableHDU.from_columns([
            fits.Column(name="DAT_FREQ", format="8E", array=[np.linspace(1000, 1500, 8)]),
            fits.Column(name="DATA", format="512B", dim="(8,4,16)", array=[values]),
        ])
        table.header.update(TBIN=.001, NSBLK=16, NCHAN=8, NPOL=4, NBITS=8)
        primary = fits.PrimaryHDU()
        primary.header.update(STT_IMJD=60000, STT_SMJD=0, STT_OFFS=(index - 1) * .016)
        path = raw / f"raw-M01_{index:04d}.fits"
        fits.HDUList([primary, table]).writeto(path)
        if index == 2:
            path.with_suffix(".fits.xz").write_bytes(lzma.compress(path.read_bytes()))
            path.unlink()
    base = tmp_path.as_posix()[len(tmp_path.drive):].lstrip("/")
    row = dict(base=base, project="project", name="raw", date="20200806", beam=1,
               dm=0.0, time=.017999999999, segment_length=8, output_date="20200806_2",
               raw_prefix="raw-M01", start_sample=14, raw_last_index=2, raw_start_mjd=60000.)
    if merged_origin:
        row["output_start_mjd"] = 60000.-1/86400
    key = tuple(row[k] for k in ("base", "project", "name", "date", "beam", "dm"))
    output = tmp_path / "cut"
    date, _, observation = batch_cut.run_group((key, [row], output, "FRBTEST", 65536, 1, False, True))
    batch_cut.save_obs_json(output / date, [observation], "FRBTEST", date)
    cut = next((output / "20200806_2").glob("*.h5"))
    with h5py.File(cut, "r") as h:
        np.testing.assert_array_equal(h["data"][:], all_data[14:22])
        assert h.attrs["start_sample"] == (1014 if merged_origin else 14)
        assert h.attrs["file_mjd"] == pytest.approx(60000.+.014/86400, abs=1e-10)
        if merged_origin:
            assert cut.name.endswith("000001014.h5")
            assert h.attrs["toa_sec"] == pytest.approx(1.018)
            assert h.attrs["obs_start_mjd"] == 60000.-1/86400
        assert h.attrs["segment_length"] == 8
        from after.obs_metadata import CUT_FIELDS
        assert set(h.attrs) == set(CUT_FIELDS)
    import json
    obs = json.loads((output/"20200806_2"/"obs_info.json").read_text())
    assert obs["observations"][0]["obs_start_mjd"] == 60000.
