import numpy as np
import pytest

from nowcast_midas import MIDAS, OLS, MultiMIDAS
from nowcast_midas import __all__ as root_all
from nowcast_midas.combo_weights import __all__ as combo_weights_all
from nowcast_midas.midas import __all__ as midas_all
from nowcast_midas.midas_combo import __all__ as midas_combo_all
from nowcast_midas.multi_midas import __all__ as multi_midas_all
from nowcast_midas.ols import __all__ as ols_all
from nowcast_midas.plots.midas import __all__ as midas_plots_all
from nowcast_midas.plots.midas_combo import __all__ as combo_plots_all
from nowcast_midas.plots.style import __all__ as style_all
from nowcast_midas.specs import __all__ as specs_all
from nowcast_midas.temporal_weights import __all__ as temporal_weights_all
from nowcast_midas.utils import __all__ as utils_all
from nowcast_midas.utils import sample_combo_data


def test_root_exports_only_user_facing_types():
    assert set(root_all) == {
        "MIDAS",
        "OLS",
        "MidasCombo",
        "MultiMIDAS",
        "FittedMidas",
        "FittedOLS",
        "FittedMultiMidas",
        "VariableFit",
        "VariableSpec",
        "MidasSpec",
        "MultiMidasSpec",
        "OLSSpec",
        "ComboSpec",
    }


def test_supported_submodule_exports_are_explicit():
    assert set(midas_all) == {"MIDAS", "FittedMidas"}
    assert set(midas_combo_all) == {"MidasCombo"}
    assert set(multi_midas_all) == {
        "MultiMIDAS",
        "VariableFit",
        "FittedMultiMidas",
    }
    assert set(ols_all) == {"OLS", "FittedOLS"}
    assert set(specs_all) == {
        "VariableSpec",
        "MidasSpec",
        "MultiMidasSpec",
        "OLSSpec",
        "ComboSpec",
    }
    assert set(temporal_weights_all) == {
        "exp_almon",
        "beta",
        "almon",
        "unrestricted",
        "get_weights",
    }
    assert set(combo_weights_all) == {
        "fit_average",
        "fit_error_based_weights",
        "fit_regression_weights",
        "clipped_ols",
        "constrained_least_squares",
    }
    assert set(utils_all) == {"sample_data", "sample_combo_data"}


def test_plotting_modules_have_no_wildcard_exports():
    assert midas_plots_all == []
    assert combo_plots_all == []
    assert style_all == []


@pytest.mark.parametrize(
    ("model_type", "variable", "kwargs"),
    [
        (MIDAS, "monthly_1", {}),
        (OLS, "quarterly_1", {}),
        (MultiMIDAS, "monthly_1", {"variables": ["monthly_1"]}),
    ],
)
def test_standalone_shifts_are_offsets_from_the_regressor_quarter(
    model_type, variable, kwargs
):
    target, regressors, _ = sample_combo_data()
    reg = regressors.loc[regressors["variable"] == variable]
    with pytest.raises(TypeError, match="unexpected keyword argument 'horizons'"):
        model_type(horizons=[0, 2], **kwargs)
    model = model_type(shifts=[-1, 0, 2], **kwargs).fit(target, reg)

    fc = model.forecast(reg)
    origin = reg["date"].max().to_period("Q")
    assert list(zip(fc["shift"], fc["date"].dt.to_period("Q"))) == [
        (-1, origin - 1),
        (0, origin),
        (2, origin + 2),
    ]
    for frame in (model.fits_df_, fc, model.forecast_decomp(reg)):
        assert set(frame["shift"]) == {-1, 0, 2}
        assert "horizon" not in frame.columns


@pytest.mark.parametrize(
    ("model_type", "kwargs"),
    [(MIDAS, {}), (OLS, {}), (MultiMIDAS, {"variables": ["x"]})],
)
def test_leading_shift_uses_last_target_only_when_next_indicator_is_observed(
    model_type, kwargs
):
    target, reg, _ = sample_combo_data(
        n_quarters=9,
        n_lags=1,
        monthly_vars=["x"],
        quarterly_vars=[],
        method="almon",
        theta_true=[1.0],
        shift=-1,
        noise=0,
        outlier_date=None,
    )
    train = target.iloc[:-1]
    if model_type is OLS:
        reg = reg.loc[reg["date"].dt.is_quarter_end]
    model = model_type(n_lags=1, shifts=[-1, 0], **kwargs).fit(train, reg)
    fit = model.fits_[-1]
    np.testing.assert_array_equal(fit.dates, train["date"])
    np.testing.assert_allclose(fit.fitted_values, train["value"])

    reg = reg.copy()
    reg.loc[reg["date"] > train["date"].iloc[-1], "value"] = np.nan
    fit = model.fit(train, reg).fits_[-1]
    np.testing.assert_array_equal(fit.dates, train["date"].iloc[:-1])
    np.testing.assert_allclose(fit.fitted_values, train["value"].iloc[:-1])


@pytest.mark.parametrize(
    ("model_type", "kwargs"),
    [(MIDAS, {}), (OLS, {}), (MultiMIDAS, {"variables": ["x"]})],
)
def test_leading_indicator_keeps_dummies_and_own_lags_on_target_dates(
    model_type, kwargs
):
    target, reg, _ = sample_combo_data(
        n_quarters=40,
        n_lags=1,
        monthly_vars=["x"],
        quarterly_vars=[],
        outlier_date=None,
    )
    quarterly = reg.loc[reg["date"].dt.is_quarter_end]
    x = quarterly["value"].to_numpy()[-len(target) :]
    y = target["value"].to_numpy(copy=True)
    for t in range(1, len(y) - 2):
        y[t] = 1 + 2 * x[t + 2] + 0.4 * y[t - 1] + 5 * (t == 8)
    target["value"] = y
    if model_type is OLS:
        reg = quarterly
    model = model_type(
        n_lags=1,
        shifts=[-2],
        n_ar_lags=1,
        dummy_periods=[target["date"].iloc[8]],
        **kwargs,
    ).fit(target, reg)

    fit = model.fits_[-2]
    np.testing.assert_array_equal(fit.dates, target["date"].iloc[1:-2])
    np.testing.assert_allclose(fit.phi, [0.4])
    np.testing.assert_allclose(fit.gamma, [5.0])
    fc = model.forecast(reg).iloc[0]
    assert fc["date"] == target["date"].iloc[-3]
    assert fc["value"] == pytest.approx(y[-3])
    assert model.forecast_decomp(reg)["contribution"].sum() == pytest.approx(y[-3])


@pytest.mark.parametrize("shift", [1, 2])
@pytest.mark.parametrize(
    ("model_type", "kwargs"),
    [(MIDAS, {}), (OLS, {}), (MultiMIDAS, {"variables": ["x"]})],
)
def test_lagging_indicator_forecast_uses_own_lags_before_indicator_quarter(
    model_type, kwargs, shift
):
    target, reg, _ = sample_combo_data(
        n_quarters=40,
        n_lags=1,
        monthly_vars=["x"],
        quarterly_vars=[],
        outlier_date=None,
    )
    quarterly = reg.loc[reg["date"].dt.is_quarter_end]
    x = quarterly["value"].to_numpy()[-len(target) :]
    y = target["value"].to_numpy(copy=True)
    for t in range(shift + 1, len(y)):
        y[t] = 1 + 2 * x[t - shift] + 0.4 * y[t - shift - 1]
    target["value"] = y
    # The indicator and the training target end in the same quarter.
    train = target.iloc[:-shift]
    reg = quarterly if model_type is OLS else reg
    reg = reg.loc[reg["date"] <= train["date"].iloc[-1]]
    model = model_type(n_lags=1, shifts=[shift], n_ar_lags=1, **kwargs).fit(train, reg)

    np.testing.assert_allclose(model.fits_[shift].phi, [0.4])
    fc = model.forecast(reg).iloc[0]
    assert fc["date"] == target["date"].iloc[-1]
    assert fc["value"] == pytest.approx(y[-1])
    assert model.forecast_decomp(reg)["contribution"].sum() == pytest.approx(y[-1])
