# The MIDAS model

This page covers the single-indicator
[`MIDAS`](../api.md#nowcast_midas.midas.MIDAS) class: how to specify it,
estimate it (OLS vs NLS), add AR lags and outlier dummies, fit multiple
shifts in one call, and produce out-of-sample forecasts.

## Model

For a target shift of $h$ quarters, the direct MIDAS regression of a low-frequency target
$y_{t+h}$ on a single high-frequency indicator $x_{t,j}$
($j=0,\dots,K-1$) is

$$
y_{t+h} \;=\; \alpha_h \;+\; \beta_h \sum_{j=0}^{K-1} w_h(j;\theta_h)\, x_{t,j}
   \;+\; \mathbf{d}_{t+h}^{\!\top}\gamma_h
   \;+\; \sum_{k=1}^{p} \phi_{h,k}\, y_{\min(t,t+h)-k}
   \;+\; \varepsilon_{t+h}.
$$

* $K$ = `n_lags` high-frequency lags per low-frequency observation.
* $w_h(j;\theta_h)$ = weight scheme controlled by a small number of
  shape parameters $\theta_h$.
* $\mathbf{d}_{t+h}$ = optional outlier-dummy block.
* $p$ = `n_ar_lags` autoregressive lags of the target.
* All parameters are **shift-specific** (one set per $h$).

## Input data

`fit` takes two **2-column** DataFrames — a quarterly `target` and a
monthly `regressors` frame, each with exactly the columns `date` and
`value`. The frequencies are inferred from the date spacing:

```python
# illustrative shape — build these from your own data
target = pd.DataFrame({"date": q_dates, "value": y})  # quarterly
regressors = pd.DataFrame({"date": m_dates, "value": x})  # monthly
```

The examples on this page use the built-in simulator so every block runs
as-is. Each later block continues from the names defined here:

```python
from nowcast_midas import MIDAS
from nowcast_midas.utils import sample_data

# date/value quarterly target + date/value monthly indicator
target, regressors = sample_data(n_obs=100, seed=42)
```

## Specifying the model

```python
from nowcast_midas import MIDAS

model = MIDAS(
    method="almon",  # 'almon', 'exp_almon', 'beta', 'unrestricted'
    n_lags=6,  # high-frequency lags per low-frequency obs
    n_pars_weights=2,  # shape parameters of the weight scheme
    estimator=None,  # 'ols' / 'nls' (auto-selected from method)
    shifts=[0, 1, 4],  # target offsets in quarters (default: [0])
    start_lag=0,  # shift the lag window forward by k high-frequency periods
    n_ar_lags=0,  # autoregressive lags of y (0 = no AR term)
    dummy_periods=None,  # list[pd.Timestamp] of outlier quarters
)
```

!!! note "Model shift vs. forecast horizon"
    `shifts=[-1, 0, 1]` pairs `X[t]` with `y[t-1]`, `y[t]`, and `y[t+1]`
    in three separate models. `MidasCombo(horizons=2)` requests the next two
    target quarters. Which shift supplies each step depends on the latest
    indicator release.

    **Migration:** On `MIDAS`, `OLS`, and `MultiMIDAS`, replace `horizons=`
    with `shifts=`. For standalone summaries, plots, and data simulators,
    replace `horizon=` with `shift=`. Read `shift` instead of `horizon` in
    standalone fit, forecast, and decomposition tables. The combo API is unchanged.

### Weighting schemes (`method`)

| method          | weight $w(j;\theta)$                                   | parameters        | typical estimator |
|-----------------|--------------------------------------------------------|-------------------|-------------------|
| `unrestricted`  | $\theta_j$                                             | $K$               | OLS               |
| `almon`         | $\sum_{i=0}^{P-1} \theta_i\, j^{i}$                    | `n_pars_weights`  | OLS (linear in $\theta$) |
| `exp_almon`     | $\exp\!\big(\theta_1 j + \theta_2 j^2\big) / Z$        | `n_pars_weights`  | NLS               |
| `beta`          | Beta-density profile on $[0,1]$                        | 2                 | NLS               |

`unrestricted` and `almon` are **linear in their parameters**, so the
model reduces to a closed-form least-squares problem (`estimator='ols'`).
`exp_almon` and `beta` are non-linear; the package estimates them by
`least_squares` with an analytical Jacobian (`estimator='nls'`).

See the [weighting schemes page](../methods/combo.md#temporal-weights)
for full definitions.

### Estimator (`estimator`)

* `None` (default) — `ols` for `almon`/`unrestricted`, `nls` otherwise.
* `'ols'` — only valid for `almon`/`unrestricted`; a `ValueError` is
  raised otherwise.
* `'nls'` — always available; uses Levenberg-Marquardt with an
  analytical Jacobian. This method is slower but required for the
  non-linear schemes.

### Autoregressive lags (`n_ar_lags`)

Setting `n_ar_lags=p` appends $p$ lags of the dependent variable
from before the earlier of the indicator and target quarters. The coefficients
$\phi_{h,k}$ are estimated **jointly** with the MIDAS parameters
(closed-form OLS for `almon`/`unrestricted`, NLS otherwise) and
available as `fit.phi`.

### Outlier dummies (`dummy_periods`)

`dummy_periods=[ts1, ts2, ...]` adds one binary column per listed
quarter to the design matrix. The estimated coefficients live in
`fit.gamma` and represent the additive shift on $y_{t+h}$ at those
quarters. Dummies travel with the **target** (so they are aligned with
$y_{t+h}$, not with $X_t$).

## Fitting and direct multi-shift estimation

```python
model.fit(target, regressors)
```

For each $h$ in `shifts`, `fit()` pairs $X_t$ with $y_{t+h}$ wherever
both observations are available. For example, at shift -1 a Q3 target
pairs with the Q4 indicator, even if Q3 is the last observed target.
If the Q4 indicator is not yet available, the fit omits that pair.
Each fit is stored in `model.fits_`:

```python
model.fits_[0]  # y[t]   ~ X[t]
model.fits_[1]  # y[t+1] ~ X[t]
model.fits_[4]  # y[t+4] ~ X[t]
```

Each entry is a `FittedMidas` dataclass with:

| attribute        | shape           | meaning                              |
|------------------|-----------------|--------------------------------------|
| `alpha`          | scalar          | intercept $\alpha_h$                 |
| `beta`           | scalar          | scale $\beta_h$ (always $1$ in OLS, absorbed into `weights`) |
| `theta`          | $(\text{n\_pars\_weights},)$ | weight-shape parameters $\theta_h$ |
| `weights`        | `(n_lags,)`     | resolved weight vector $w_h(\cdot)$  |
| `gamma`          | `(n_dummies,)`  | dummy coefficients                   |
| `phi`            | `(n_ar_lags,)`  | AR coefficients                      |
| `fitted_values`  | `(T_h,)`        | $\hat y$ on the valid rows          |
| `residuals`      | `(T_h,)`        | $y - \hat y$                         |
| `nobs`           | int             | number of observations used          |
| `y`, `X`         | arrays          | the data fitted at this shift      |

The model drops rows with missing required lags, including rows affected by
insufficient monthly data or AR warm-up. `model.valid_mask_` records the
target rows used for estimation.

## Forecasting

```python
fc = model.forecast(regressors)
```

`forecast()` produces a **long-format** DataFrame with columns
`date`, `shift`, `spec`, `value` — one row per fitted shift. `spec`
is the indicator name (the regressor `variable` value, or `"target"`
when the frame has no `variable` column):

```
        date  shift    spec  value
0 2025-03-31      0  target   1.23
1 2025-06-30      1  target   1.18
2 2026-03-31      4  target   1.05
```

Mechanics:

* The **latest available regressor date** $T_X$ is the latest date in
  `regressors_forecast` with a finite value. This date supplies the most
  timely regressor observation; the model applies no additional cap.
* Direct forecasting fits $y_{t+h} \sim X_t$, so for each shift $h$ the
  lag row is built at $T_X$ and the forecast target date is
  $T_X + h$ quarters (`latest_regressor_date + h * 3 months`).
* If $T$ is the last observed target quarter, combo horizon $s$ targets
  $T+s+1$. The shift required from this indicator is $h=(T+s+1)-T_X$.
* If the model uses dummies, the dummy row is built at the
  **forecast target date** (consistent with the in-sample alignment).
* For negative shifts, AR lags use the $p$ quarters immediately before
  the forecast target. If a required target value is unavailable, the
  forecast is `NaN`. For zero and positive shifts, the model uses the
  $p$ most recent training target values.

A forecast is out of sample when $T_X+h$ falls after the last training
target. For example, with $h=-1$ and the last target in Q1, a Q2
nowcast uses an indicator already available for Q3.

### Long-format outputs

`fit()` also stores the in-sample fitted values as
`model.fits_df_` (`date`, `shift`, `value`), and `forecast()` stores its
return value as `model.forecasts_df_` (`date`, `shift`, `spec`, `value`).

### Forecast decomposition

```python
dec = model.forecast_decomp(regressors, regressor_name="indicator")
```

Splits every shift's point forecast into additive components
(`intercept`, the weighted MIDAS block, `dummy_i`, `ar_lagk`) that sum
back to the value returned by `forecast()`. Columns: `shift`, `date`,
`component`, `contribution`, `weight`. See
[Interpreting decompositions](decomposition.md).

## Inspecting and plotting

```python
model.summary()  # text summary of every fitted shift
model.summary(shift=0)  # only h=0
model.plot_fit(shift=0)  # in-sample fit
model.plot_weights(shift=0)  # resolved weight vector w(j;θ)
```

## Synthetic data with a built-in DGP

`utils.sample_data(shift=h, ...)` simulates a target that follows the
MIDAS DGP at shift $h$:

$$
y_{t+h} \;=\; \alpha \;+\; \beta\, X_t\, w \;+\; \varepsilon_{t+h}.
$$

Fitting `MIDAS(..., shifts=[h])` on this data should recover the
generating parameters and produce essentially zero residuals when
`noise=0`. The package's exact-recovery tests rely on this.

```python
from nowcast_midas.utils import sample_data

target, regressors = sample_data(
    n_obs=200,
    n_lags=6,
    noise=1e-10,
    seed=0,
    shift=4,
    method="almon",
)
model = MIDAS(method="almon", n_lags=6, shifts=[4]).fit(target, regressors)
```
