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
    model = model_type(shifts=[0, 2], **kwargs).fit(target, reg)

    fc = model.forecast(reg)
    origin = reg["date"].max().to_period("Q")
    assert list(zip(fc["shift"], fc["date"].dt.to_period("Q"))) == [
        (0, origin),
        (2, origin + 2),
    ]
    for frame in (model.fits_df_, fc, model.forecast_decomp(reg)):
        assert set(frame["shift"]) == {0, 2}
        assert "horizon" not in frame.columns
