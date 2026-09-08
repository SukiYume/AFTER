# -*- coding: utf-8 -*-
# fmt: off

"""用合成 catalog 验证 dashboard 的用户可见行为。"""

from argparse import Namespace
import json

import numpy as np
import pandas as pd
import pytest

from after import burst_dashboard as bd
from after.provenance import file_sha256


def _make_csv(path, n=40, reliable_rm=True, seed=1):
    """造一份列齐全的合成 burst CSV，reliable_rm 控制 RM 显著性高/低。"""
    rng     = np.random.default_rng(seed)
    toa     = np.sort(59800.0 + np.cumsum(rng.exponential(0.0008, n)))
    fluence = rng.lognormal(0.4, 0.8, n)
    sig     = rng.uniform(6, 9, n) if reliable_rm else rng.uniform(0, 3, n)
    pd.DataFrame(
        {
            "file_name": [f"FRB121102-20260626-M01-{i // 6:02d}.h5" for i in range(n)],
            "burst_idx": [i % 6 for i in range(n)],
            "toa_mjd": toa,
            "snr": rng.uniform(4, 38, n),
            "flux_peak": rng.uniform(0.2, 5, n),
            "fluence": fluence,
            "width": rng.uniform(0.5, 12, n),
            "freq_low": rng.uniform(1000, 1100, n),
            "freq_high": rng.uniform(1300, 1450, n),
            "bandwidth": rng.uniform(150, 400, n),
            "dm": rng.normal(565, 4, n),
            "dm_err": rng.uniform(1, 9, n),
            "rm": rng.normal(1e5, 500, n),
            "rm_err": rng.uniform(20, 80, n),
            "rm_significance": sig,
            "linear_frac": rng.uniform(20, 95, n),
            "linear_frac_err": rng.uniform(2, 8, n),
            "circular_frac": rng.uniform(-20, 30, n),
            "circular_frac_err": rng.uniform(2, 8, n),
            "center_freq": rng.uniform(1150, 1350, n),
        }
    ).to_csv(path, index=False)


def _args():
    return Namespace(
        snr_threshold             = 5.0,
        dm_err_threshold          = 5.0,
        reference_dm              = 565.0,
        rm_significance_threshold = 5.0,
        top_n                     = 10,
    )


def _build(tmp, n, reliable_rm):
    csv = tmp / "burst_results.csv"
    out = tmp / "burst_dashboard.html"
    _make_csv(csv, n=n, reliable_rm=reliable_rm)
    df   = bd.load_results(csv, 5.0)
    meta = bd.infer_metadata(df, csv)
    return df, bd.build_html(df, csv, out, tmp, meta, _args())


def test_dashboard_renders_reliable_rm_catalog(tmp_path):
    df, html = _build(tmp_path, n=40, reliable_rm=True)

    assert bool(df["rm_reliable"].any())
    for marker in (
        "BURST CATALOG",
        "SIGNAL PROPERTIES",
        "累积通量分布",
        "累积计数",
        "偏振与 RM",
        "<!doctype html>",
    ):
        assert marker in html, f"缺少标记: {marker}"
    expected_fluence_bw = bd.fmt_value(
        bd.fluence_bandwidth_jy_ms_ghz(df), 2, " Jy ms GHz"
    )
    assert "FLUENCE × BW" in html
    assert expected_fluence_bw in html
    assert str(tmp_path.resolve()) not in html
    assert "fonts.googleapis.com" in html
    assert "ENERGY FLUENCE" not in html
    assert 'class="print-hide"' not in html
    assert "打印仅显示" not in html


def test_dashboard_omits_polarization_without_reliable_rm(tmp_path):
    _, html = _build(tmp_path, n=40, reliable_rm=False)

    assert "偏振与 RM" not in html
    assert "累积通量分布" in html


def test_dashboard_marks_rows_above_print_limit(tmp_path):
    _, html = _build(tmp_path, n=260, reliable_rm=True)

    assert 'class="print-hide"' in html
    assert "打印仅显示" in html

def test_dashboard_separates_unavailable_failed_and_non_detection(tmp_path):
    path = tmp_path / "burst_results.csv"
    _make_csv(path, n=4)
    data = pd.read_csv(path)
    data["pol_status"] = ["ok", "failed", "unavailable", "ok"]
    data["rm_status"] = ["detected", "failed", "unavailable", "not_detected"]
    data.to_csv(path, index=False)
    frame = bd.load_results(path, 5.)
    assert frame["rm_reliable"].tolist() == [True, False, False, False]
    note = bd._rm_status_note(frame)
    assert "计算失败 1 条" in note
    assert "观测产品不可用 1 条" in note
    assert "范围内未检出 1 条" in note


def test_dashboard_renders_confirmed_zero_burst_state(tmp_path):
    path = tmp_path / "burst_results.csv"
    pd.DataFrame(columns=["file_name", "burst_idx", "rm", "rm_err", "rm_significance"]).to_csv(path, index=False)
    (tmp_path / "analysis_manifest.json").write_text(json.dumps({
        "status": "no_bursts", "csv_sha256": file_sha256(path),
        "file_count": 3, "intentionally_empty_files": 3,
    }), encoding="utf-8")
    frame = bd.load_results(path, 5.)
    metadata = bd.infer_metadata(frame, path, source="FRBTEST", date="20260908")
    html = bd.build_html(frame, path, tmp_path / "dashboard.html", tmp_path, metadata, _args())
    assert "候选复核完成，保留 0 个 burst" in html
    assert "本轮处理 3 个文件" in html
    assert "<!doctype html>" in html


@pytest.mark.parametrize("invalid_count", [2, 4])
def test_dashboard_preserves_invalid_regions_and_explains_measurement_coverage(tmp_path, invalid_count):
    path = tmp_path / "burst_results.csv"
    _make_csv(path, n=4)
    data = pd.read_csv(path)
    data["properties_status"] = "ok"
    data["properties_error_reason"] = ""
    data["dm_status"] = "ok"
    data["pol_status"] = "ok"
    data["rm_status"] = "detected"
    invalid_rows = data.index[:invalid_count]
    numeric = [name for name in bd.NUMERIC_COLUMNS if name in data and name != "burst_idx"]
    data.loc[invalid_rows, numeric] = np.nan
    data.loc[invalid_rows, ["properties_status", "dm_status", "pol_status", "rm_status"]] = "invalid"
    data.loc[invalid_rows, "properties_error_reason"] = "标注频带内没有有效通道"
    data.to_csv(path, index=False)

    frame = bd.load_results(path, 5.)
    metadata = bd.infer_metadata(frame, path)
    html = bd.build_html(frame, path, tmp_path / "dashboard.html", tmp_path, metadata, _args())

    assert len(frame) == 4
    assert int(frame["rm_reliable"].sum()) == 4 - invalid_count
    assert "标注频带内没有有效通道" in html
    assert "强度测量无效原因" in html
    if invalid_count == 4:
        assert "当前有效测量为 0 条" in html
        assert "4 个已标注区域" in html
    else:
        assert "有效强度测量 2 / 4 条" in html
        assert "SIGNAL PROPERTIES" in html


@pytest.mark.parametrize("state", ["failed", "running", "completed"])
def test_dashboard_rejects_failed_running_or_mismatched_analysis(tmp_path, state):
    path = tmp_path / "burst_results.csv"
    _make_csv(path, n=1)
    (tmp_path / "analysis_manifest.json").write_text(json.dumps({
        "status": state, "csv_sha256": "old-content", "error": "missing labels",
    }), encoding="utf-8")
    with pytest.raises(ValueError):
        bd.load_results(path, 5.)

# fmt: on
