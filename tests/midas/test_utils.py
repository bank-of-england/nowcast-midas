"""Direct tests for data and lag-matrix helpers in :mod:`nowcast_midas.utils`.

`~nowcast_midas.utils.sample_data` and
`~nowcast_midas.utils.sample_combo_data` underpin most of the test
suite. These tests pin down their output schema, seed reproducibility,
shift validation, triangular lag construction, and optional target outlier.
"""

import numpy as np
import pandas as pd
import pytest

from nowcast_midas.utils import (
    _build_lag_matrix,
    _build_quarterly_lag_matrix,
    sample_combo_data,
    sample_data,
)


def test_monthly_triangle_lag_matrix_uses_target_aligned_vintages():
    vintages = [
        (pd.Timestamp("2024-08-31"), 100),
        (pd.Timestamp("2024-11-30"), 200),
        (pd.Timestamp("2025-02-28"), 300),
    ]
    rows = []
    for vintage, offset in vintages:
        for index, date in enumerate(pd.date_range("2024-01-31", vintage, freq="ME")):
            rows.append(
                {
                    "date": date,
                    "value": offset + index,
                    "triangle_vintage_date": vintage,
                }
            )
    regressors = pd.DataFrame(rows)

    matrix = _build_lag_matrix(
        [pd.Timestamp("2024-12-31"), pd.Timestamp("2025-03-31")],
        regressors,
        n_lags=3,
    )

    np.testing.assert_array_equal(matrix, [[210, 209, 208], [313, 312, 311]])


def test_quarterly_triangle_lag_matrix_steps_back_by_quarter():
    vintages = [
        (pd.Timestamp("2024-06-30"), 100),
        (pd.Timestamp("2024-09-30"), 200),
    ]
    rows = []
    for vintage, offset in vintages:
        for index, date in enumerate(pd.date_range("2023-03-31", vintage, freq="QE")):
            rows.append(
                {
                    "date": date,
                    "value": offset + index,
                    "triangle_vintage_date": vintage,
                }
            )
    regressors = pd.DataFrame(rows)

    matrix = _build_quarterly_lag_matrix(
        [pd.Timestamp("2024-06-30"), pd.Timestamp("2024-09-30")],
        regressors,
        n_lags=2,
    )

    np.testing.assert_array_equal(matrix, [[105, 104], [206, 205]])


def test_blank_triangle_vintage_dates_keep_standard_lag_behavior():
    regressors = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-31", periods=3, freq="ME"),
            "value": [1.0, 2.0, 3.0],
            "triangle_vintage_date": ["", None, ""],
        }
    )

    matrix = _build_lag_matrix(pd.Timestamp("2024-03-31"), regressors, n_lags=2)

    np.testing.assert_array_equal(matrix, [[3.0, 2.0]])


# --------------------------------------------------------------------------- #
#  sample_data                                                                #
# --------------------------------------------------------------------------- #


def test_sample_data_schema_and_dtypes():
    target, regressors = sample_data(n_obs=80, n_lags=6, seed=0)
    assert list(target.columns) == ["date", "value"]
    assert list(regressors.columns) == ["date", "value"]
    assert pd.api.types.is_datetime64_any_dtype(target["date"])
    assert pd.api.types.is_datetime64_any_dtype(regressors["date"])
    assert pd.api.types.is_float_dtype(target["value"])
    assert not target["value"].isna().any()
    # One monthly row per month spanning the (padded) quarterly range.
    assert len(regressors) > 3 * len(target)


def test_sample_data_is_reproducible_for_a_seed():
    a_t, a_r = sample_data(n_obs=60, seed=123)
    b_t, b_r = sample_data(n_obs=60, seed=123)
    pd.testing.assert_frame_equal(a_t, b_t)
    pd.testing.assert_frame_equal(a_r, b_r)


def test_sample_data_seed_changes_values_not_dates():
    a_t, _ = sample_data(n_obs=60, seed=1)
    b_t, _ = sample_data(n_obs=60, seed=2)
    pd.testing.assert_series_equal(a_t["date"], b_t["date"])
    assert not np.allclose(a_t["value"], b_t["value"])


@pytest.mark.parametrize("shift", [-40, 999])
def test_sample_data_shift_out_of_range_raises(shift):
    with pytest.raises(ValueError, match="shift must be in"):
        sample_data(n_obs=40, seed=0, shift=shift)


def test_sample_data_negative_ar_lags_raises():
    with pytest.raises(ValueError, match="n_ar_lags must be >= 0"):
        sample_data(n_obs=40, seed=0, n_ar_lags=-1)


def test_sample_data_ar_lags_embed_persistence():
    target_ar, _ = sample_data(n_obs=200, seed=0, n_ar_lags=2, phi_true=[0.6, 0.0])
    target_iid, _ = sample_data(n_obs=200, seed=0, n_ar_lags=0)
    ac_ar = target_ar["value"].autocorr(lag=1)
    ac_iid = target_iid["value"].autocorr(lag=1)
    assert ac_ar > ac_iid


# --------------------------------------------------------------------------- #
#  sample_combo_data                                                          #
# --------------------------------------------------------------------------- #


def test_sample_combo_data_long_format_schema():
    target, regressors, info = sample_combo_data(n_quarters=48, seed=0, shift=1)
    expected = {"date", "variable", "frequency", "value"}
    assert set(target.columns) == expected
    assert set(regressors.columns) == expected
    assert set(regressors["frequency"].unique()) == {"ME", "QE"}
    assert set(info["monthly_vars"]).issubset(set(regressors["variable"]))
    assert set(info["quarterly_vars"]).issubset(set(regressors["variable"]))
    assert len(info["weights"]) == 6
    assert info["shift"] == 1
    assert "horizon" not in info


def test_sample_combo_data_custom_variable_names():
    _target, regressors, info = sample_combo_data(
        n_quarters=48,
        seed=0,
        monthly_vars=["soft_1", "soft_2"],
        quarterly_vars=["hard_1"],
    )
    assert info["monthly_vars"] == ["soft_1", "soft_2"]
    monthly = regressors[regressors["frequency"] == "ME"]
    assert set(monthly["variable"].unique()) == {"soft_1", "soft_2"}


def test_sample_combo_data_is_reproducible_for_a_seed():
    a_t, a_r, _ = sample_combo_data(n_quarters=44, seed=7)
    b_t, b_r, _ = sample_combo_data(n_quarters=44, seed=7)
    pd.testing.assert_frame_equal(a_t, b_t)
    pd.testing.assert_frame_equal(a_r, b_r)


def test_sample_combo_data_outlier_is_injected_at_requested_quarter():
    clean_t, _, _ = sample_combo_data(n_quarters=48, seed=3, outlier_date=None)
    shocked_t, _, info = sample_combo_data(
        n_quarters=48, seed=3, outlier_date="2020-06-30", outlier_size=-25.0
    )

    assert info["outlier_date"] == pd.Timestamp("2020-06-30")
    diff = shocked_t["value"].to_numpy() - clean_t["value"].to_numpy()

    hit = shocked_t["date"] == pd.Timestamp("2020-06-30")
    assert np.isclose(diff[hit.to_numpy()][0], -25.0)
    # Every other quarter is untouched.
    np.testing.assert_allclose(diff[~hit.to_numpy()], 0.0, atol=1e-12)


def test_sample_combo_data_outlier_date_none_disables_shock():
    _, _, info = sample_combo_data(n_quarters=48, seed=3, outlier_date=None)
    assert info["outlier_date"] is None


def test_sample_combo_data_outlier_outside_sample_raises():
    with pytest.raises(ValueError, match="not one of the simulated quarters"):
        sample_combo_data(n_quarters=20, seed=0, outlier_date="1990-06-30")


@pytest.mark.parametrize("shift", [-20, 999])
def test_sample_combo_data_shift_out_of_range_raises(shift):
    with pytest.raises(ValueError, match="shift must be in"):
        sample_combo_data(n_quarters=20, seed=0, shift=shift)
