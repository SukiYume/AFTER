# fmt: off

from types import SimpleNamespace

import numpy as np
import h5py
import pytest

from batch_processing import batch_calibration


class _FakeFits:
    def __enter__(self):
        return [None, SimpleNamespace(header={"NCHAN": 8})]

    def __exit__(self, *args):
        del args
        return False


def _base_group(**updates):
    group = {
        "source": "FRB190520",
        "date": "20200806_2",
        "output_dir": "/cal/20200806_2",
        "h5_list": ["/cut/burst.h5"],
        "cal_fits_path": "/cut/20200806_2/good-M01_0001.fits",
        "cal_fits_candidates": ["/cut/20200806_2/good-M01_0001.fits"],
        "cal_npz": "/cal/tcal.npz",
        "ra": "00h00m00s",
        "dec": "00d00m00s",
        "beam": 1,
        "down_time": None,
        "down_freq": None,
        "rfi_fft": True,
        "time_crop_samples": None,
        "target_time_reso": 0.000786432,
        "output_time_samples": 512,
    }
    group.update(updates)
    return group


def _patch_static_inputs(monkeypatch):
    monkeypatch.setattr(batch_calibration.fits, "open", lambda *args: _FakeFits())
    monkeypatch.setattr(
        batch_calibration,
        "load_t_cal",
        lambda *args: np.ones((2, 8), dtype=np.float32),
    )


def _capture_processed_periods(monkeypatch):
    processed = []

    def fake_process(
        h5_input_path,
        output_dir,
        noise_cal,
        t_cal,
        ra,
        dec,
        beam,
        cal_fits_path,
        cal_npz,
        **kwargs,
    ):
        del h5_input_path, output_dir, noise_cal, t_cal, ra, dec, beam, cal_npz
        processed.append((cal_fits_path, kwargs["noise_period_s"]))

    monkeypatch.setattr(batch_calibration, "process_one_burst", fake_process)
    return processed


def test_batch_calibration_falls_back_to_same_date_sibling(monkeypatch):
    """当前分段的噪声管无效时，只回退到同一天的同波束候选。"""
    attempted = []
    _patch_static_inputs(monkeypatch)
    processed_with = _capture_processed_periods(monkeypatch)

    def fake_fold(path, diagnostic_dir, noise_period_s):
        del diagnostic_dir
        attempted.append((path, noise_period_s))
        if path == "/cut/20200806_2/bad-M01_0001.fits":
            raise ValueError("噪声管跳变不为正")
        return np.ones((4, 8), dtype=np.float32)

    monkeypatch.setattr(batch_calibration, "fold_noise_cal", fake_fold)
    group = _base_group(
        cal_fits_path       = "/cut/20200806_2/bad-M01_0001.fits",
        cal_fits_candidates = [
            "/cut/20200806_2/bad-M01_0001.fits",
            "/cut/20200806_1/good-M01_0001.fits",
        ],
        noise_period_s      = 0.4,
    )

    result = batch_calibration.process_group(group)

    assert attempted == [
        ("/cut/20200806_2/bad-M01_0001.fits", 0.4),
        ("/cut/20200806_1/good-M01_0001.fits", 0.4),
    ]
    assert processed_with == [("/cut/20200806_1/good-M01_0001.fits", 0.4)]
    assert result == ("FRB190520", "20200806_2", 1, 1)


def test_batch_calibration_group_uses_explicit_noise_period(monkeypatch):
    folded_periods = []
    _patch_static_inputs(monkeypatch)
    processed_with = _capture_processed_periods(monkeypatch)

    def fake_fold(path, diagnostic_dir, noise_period_s):
        del path, diagnostic_dir
        folded_periods.append(noise_period_s)
        return np.ones((4, 8), dtype=np.float32)

    monkeypatch.setattr(batch_calibration, "fold_noise_cal", fake_fold)

    result = batch_calibration.process_group(_base_group(noise_period_s=0.2))

    assert folded_periods == [0.2]
    assert processed_with == [("/cut/20200806_2/good-M01_0001.fits", 0.2)]
    assert result == ("FRB190520", "20200806_2", 1, 1)


def test_epoch_table_selects_split_dates_without_repeating_bursts(tmp_path):
    table = tmp_path / "sources.txt"
    table.write_text(
        "# FRB_name DM RA DEC date_start date_end target_time_reso_ms\n"
        "FRB121102 545 05:31:58.70 +33:08:52.5 20220101 20241231 0.786432\n"
        "FRB121102 535 05:31:58.70 +33:08:52.5 20250101 - 0.786432\n"
    )
    records = batch_calibration.parse_dm_file(table)
    root = tmp_path / "cut"
    for date in ("20220903", "20260130_2"):
        folder = root / "FRB121102" / date
        folder.mkdir(parents=True)
        (folder / "FRB121102-M01_0001.fits").touch()
        (folder / f"FRB121102-{date}-M01-burst.h5").touch()
    groups = batch_calibration.collect_calibration_groups(root, tmp_path / "cal", records, "tcal.npz", None, None, True, None)
    assert len(groups) == 2
    paths = [p for group in groups for p in group["h5_list"]]
    assert len(paths) == len(set(paths)) == 2
    assert batch_calibration.select_source_epoch(records, "20260130_2")["dm"] == 535
    assert groups[0]["ra"] == "05h31m58.70s"
    assert groups[0]["target_time_reso"] == pytest.approx(0.000786432)
    overrides = batch_calibration.collect_calibration_groups(root, tmp_path / "cal", records, "tcal.npz", 1, None, True, None)
    assert all(group["target_time_reso"] is None and group["down_time"] == 1 for group in overrides)


def test_simultaneous_dm_rows_assign_each_h5_once(tmp_path):
    table = tmp_path / "sources.txt"
    table.write_text(
        "FRB20190417A 1378 19:39:22.73 +59:18:58.3 20211003 20211003\n"
        "FRB20190417A 1376.5 19:39:05.89 +59:19:36.8 20211003 20211003\n"
    )
    records = batch_calibration.parse_dm_file(table)
    root = tmp_path / "cut"
    folder = root / "FRB20190417A" / "20211003"
    folder.mkdir(parents=True)
    (folder / "raw-M01_0001.fits").touch()
    for index, dm in enumerate((1378, 1376.5)):
        with h5py.File(folder / f"burst-M01-{index}.h5", "w") as h:
            h.attrs["dm"] = dm
    groups = batch_calibration.collect_calibration_groups(root, tmp_path / "cal", records, "tcal.npz", None, None, True, None)
    assert len(groups) == 2
    assert {group["ra"] for group in groups} == {"19h39m22.73s", "19h39m05.89s"}
    assert sum(len(group["h5_list"]) for group in groups) == 2


def test_source_table_rejects_ambiguous_or_missing_epochs(tmp_path):
    table = tmp_path / "sources.txt"
    table.write_text(
        "FRB121102 535 05:31:58.70 +33:08:52.5 20250101 20261231\n"
        "FRB121102 535 05:31:58.71 +33:08:52.5 20260101 -\n"
    )
    with pytest.raises(ValueError, match="Overlapping"):
        batch_calibration.parse_dm_file(table)
    records = [{"name": "FRB121102", "dm": 535, "date_start": "20250101", "date_end": "20261231"}]
    with pytest.raises(ValueError, match="found 0"):
        batch_calibration.select_source_epoch(records, "20220903")

# fmt: on


def test_cli_requires_an_explicit_source_table(monkeypatch):
    monkeypatch.setattr("sys.argv", ["batch_calibration.py"])
    with pytest.raises(SystemExit) as exc:
        batch_calibration.parse_args()
    assert exc.value.code == 2
    monkeypatch.setattr("sys.argv", ["batch_calibration.py", "--dm-file", "source_table.txt"])
    assert batch_calibration.parse_args().dm_file == "source_table.txt"
