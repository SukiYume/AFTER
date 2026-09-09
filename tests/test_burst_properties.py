# fmt: off

import numpy as np
import pytest

from after import burst_properties


def test_gaussian_fit_accepts_descending_axis():
    x = np.linspace(1000.0, 1500.0, 501)
    y = 0.2 + 5.0 * np.exp(-0.5 * ((x - 1250.0) / 42.466) ** 2)

    ascending  = burst_properties._fit_gaussian(x, y)
    descending = burst_properties._fit_gaussian(x[::-1], y[::-1])

    np.testing.assert_allclose(descending, ascending, rtol=1e-6, atol=1e-6)


def test_broad_bright_pulse_is_fitted_inside_its_detection_window():
    x = np.linspace(-2, 2, 81)
    y = 100 * np.exp(-0.5 * x**2)
    median = np.median(y)
    gate = (y.max() - median) / (1.4826 * np.median(np.abs(y - median)))
    assert gate < 3
    width, error, _, _ = burst_properties._fit_gaussian(x, y)
    assert width == pytest.approx(2.35482, rel=1e-5)
    assert np.isfinite(error)


def test_gaussian_fit_retains_unconstrained_error(monkeypatch):
    monkeypatch.setattr(
        burst_properties, "curve_fit",
        lambda *a, **k: (np.array([1., 0., 1., 0.]), np.full((4, 4), np.inf)),
    )
    width, error, _, _ = burst_properties._fit_gaussian(
        np.linspace(-2, 2, 20), np.arange(20, dtype=float),
    )
    assert width == pytest.approx(2.35482)
    assert np.isinf(error)


def test_integrated_gaussian_components_use_only_the_burst_box():
    t = np.arange(100) * 0.1
    freq = np.linspace(1000, 1500, 101)
    region = dict(time_start=30, time_end=70, freq_start=20, freq_end=80)
    data = np.zeros((100, 101))
    data[30:70] = (
        np.exp(-0.5 * ((t[30:70] - 5) / 0.7)**2)[:, None]
        * np.exp(-0.5 * ((freq - 1250) / 40)**2)[None, :]
    )
    data[30:70, :20] = 1e6
    noise = np.ones(100, dtype=bool)
    noise[30:70] = False
    data[noise] = np.tile(np.array([-0.01, 0.01] * 30)[:, None], (1, 101))
    result = burst_properties.calc_burst_properties(
        data, freq, 0.0001, 60000, region, noise,
        np.zeros_like(data, dtype=bool), np.ones(101, dtype=bool), n_boot=10,
    )
    assert result["width_gauss"] == pytest.approx(2.35482 * 0.7, rel=1e-5)
    assert result["bandwidth_gauss"] == pytest.approx(2.35482 * 40, rel=1e-5)


def test_bootstrap_is_reproducible_with_seed():
    source_rng = np.random.default_rng(7)
    data       = source_rng.normal(0.0, 1.0, (128, 32))
    data[60:68] += 8.0
    kwargs = {
        "stokes_I": data,
        "freq": np.linspace(1000.0, 1500.0, 32),
        "time_reso": 0.001,
        "file_mjd": 60000.0,
        "burst_region": {
            "time_start": 60,
            "time_end": 68,
            "freq_start": 0,
            "freq_end": 32,
        },
        "noise_mask": np.r_[
            np.ones(56, dtype=bool), np.zeros(16, dtype=bool), np.ones(56, dtype=bool)
        ],
        "rfi_mask": np.zeros_like(data, dtype=bool),
        "freq_index": np.ones(32, dtype=bool),
        "n_boot": 50,
    }

    first = burst_properties.calc_burst_properties(
        **kwargs, rng=np.random.default_rng(42)
    )
    second = burst_properties.calc_burst_properties(
        **kwargs, rng=np.random.default_rng(42)
    )

    assert first["flux_err"] == second["flux_err"]
    assert first["fluence_err"] == second["fluence_err"]

@pytest.mark.parametrize("empty_selection", [True, False])
def test_masked_burst_band_never_uses_signal_outside_the_label(empty_selection):
    data = np.tile(np.array([-0.1, 0.1] * 16)[:, None], (1, 4))
    data[14:18, 2:] += 10
    noise = np.ones(32, dtype=bool)
    noise[14:18] = False
    masked = np.zeros_like(data, dtype=bool)
    masked[:, :2] = True
    result = burst_properties.calc_burst_properties(
        data, np.linspace(1000, 1500, 4), 0.001, 60000,
        dict(time_start=14, time_end=18, freq_start=0, freq_end=2),
        noise, masked, np.zeros(4, dtype=bool) if empty_selection else None,
    )
    assert result["properties_status"] == "invalid"
    assert result["valid_channel_count"] == 0
    assert "有效通道" in result["properties_error_reason"]
    assert np.isnan(result["fluence"])
    assert np.isnan(result["flux_peak"])
    assert np.isnan(result["toa_mjd"])


@pytest.mark.parametrize("noise_kind", ["empty", "zero_variance", "all_nan"])
def test_invalid_background_has_no_fabricated_measurement(noise_kind):
    data = np.zeros((16, 4))
    data[6:10] = 5
    noise = np.ones(16, dtype=bool)
    noise[6:10] = False
    if noise_kind == "empty":
        noise[:] = False
    elif noise_kind == "all_nan":
        data[noise] = np.nan
    result = burst_properties.calc_burst_properties(
        data, np.linspace(1000, 1500, 4), 0.001, 60000,
        dict(time_start=6, time_end=10, freq_start=0, freq_end=4),
        noise, np.zeros_like(data, dtype=bool), np.ones(4, dtype=bool),
    )
    assert result["properties_status"] == "invalid"
    assert "背景" in result["properties_error_reason"]
    assert np.isnan(result["snr"]) and np.isnan(result["fluence"])


def test_known_fluence_keeps_saved_resolution_and_band_average():
    profile = np.array([-0.2, 0.2, -0.2, 0.2, 2., 4., 2., -0.2, 0.2, -0.2, 0.2])
    data = np.tile(profile[:, None], (1, 8))
    noise = np.ones(len(profile), dtype=bool)
    noise[4:7] = False
    result = burst_properties.calc_burst_properties(
        data, np.linspace(1000, 1500, 8), 0.0005, 60000,
        dict(time_start=4, time_end=7, freq_start=0, freq_end=8),
        noise, np.zeros_like(data, dtype=bool), np.ones(8, dtype=bool), n_boot=10,
    )
    assert result["properties_status"] == "ok"
    assert result["fluence"] == pytest.approx(4.0)
    assert result["flux_peak"] == pytest.approx(4.0)

# fmt: on
