"""Utility functions for MIDAS models and example data."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, TypeVar

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from .midas import FittedMidas

__all__ = ["sample_combo_data", "sample_data"]


def _residual_std(fit: FittedMidas, estimator: str) -> float:
    """Residual standard deviation (df-corrected).

    Parameters
    ----------
    fit : FittedMidas
        Fitted result for a single shift.
    estimator : str
        ``'ols'`` or ``'nls'``.

    Returns
    -------
    sigma : float
    """
    # NLS estimates alpha, beta, and theta; OLS fixes beta at 1.0.
    # Count the corresponding parameters for the degrees-of-freedom correction.
    n_free = len(fit.theta) + (2 if estimator == "nls" else 1)
    return float(np.sqrt((fit.residuals @ fit.residuals) / (fit.nobs - n_free)))


def _ols_fit_se(fit: FittedMidas, estimator: str) -> np.ndarray:
    """Analytical SE of in-sample fitted values (OLS only).

    Uses the hat matrix: SE_i = sigma * sqrt(h_ii).

    Parameters
    ----------
    fit : FittedMidas
        Fitted result for a single shift (must have ``A`` populated).
    estimator : str
        ``'ols'`` or ``'nls'``.

    Returns
    -------
    se : np.ndarray
    """
    A = fit.A
    sigma = _residual_std(fit, estimator)
    ATA_inv = np.linalg.pinv(A.T @ A)
    H_diag = np.einsum("ij,jk,ik->i", A, ATA_inv, A)
    return sigma * np.sqrt(H_diag)


def _ols_weight_se(
    fit: FittedMidas,
    estimator: str,
    method: str,
    n_lags: int,
    n_pars_weights: int,
) -> np.ndarray:
    """Analytical SE of estimated lag weights (OLS only).

    For ``unrestricted``: SE comes directly from the diagonal of cov(phi).
    For ``almon``: SE is propagated through the polynomial basis via the
    delta method: cov(w) = V @ cov(theta) @ V^T.

    Parameters
    ----------
    fit : FittedMidas
        Fitted result for a single shift (must have ``A`` populated).
    estimator : str
        ``'ols'`` or ``'nls'``.
    method : str
        Weighting scheme (``'unrestricted'`` or ``'almon'``).
    n_lags : int
        Number of high-frequency lags.
    n_pars_weights : int
        Number of weight-shape parameters.

    Returns
    -------
    se : np.ndarray
    """
    A = fit.A
    sigma = _residual_std(fit, estimator)
    cov_phi = sigma**2 * np.linalg.pinv(A.T @ A)

    if method == "unrestricted":
        return np.sqrt(np.diag(cov_phi)[1 : 1 + n_lags])

    j = np.arange(n_lags, dtype=float)
    V = np.column_stack([j**i for i in range(n_pars_weights)])
    cov_w = V @ cov_phi[1 : 1 + n_pars_weights, 1 : 1 + n_pars_weights] @ V.T
    return np.sqrt(np.diag(cov_w))


# ======================================================================== #
#  MIDAS lag-matrix builder                                                 #
# ======================================================================== #


def _build_lag_matrix(
    target_dates: pd.DatetimeIndex | pd.Series | np.ndarray | list | pd.Timestamp,
    regressors: pd.DataFrame,
    n_lags: int,
    start_lag: int = 0,
) -> np.ndarray:
    """Build a ``(T, n_lags)`` MIDAS regressor matrix.

    For each target date, selects the *n_lags* most recent monthly
    observations on or before that date.  Column 0 is the most recent
    lag (j = start_lag), consistent with the weight functions in
    `temporal_weights`.  Positions where a lag falls
    before the start of the monthly series are filled with ``NaN``.

    Parameters
    ----------
    target_dates : pd.DatetimeIndex | pd.Series | np.ndarray | list | pd.Timestamp
        Low-frequency target dates.  Accepts any date-like input:
        ``pd.DatetimeIndex``, ``pd.Series``, ``np.ndarray``, list of
        strings/timestamps, or a single date for forecasting.
    regressors : pd.DataFrame
        High-frequency (monthly) data for a **single** indicator.
        Must contain ``date`` and ``value`` columns. An optional
        ``triangle_vintage_date`` column labels vintage snapshots.
    n_lags : int
        Number of high-frequency lags to include.
    start_lag : int
        Index of the first lag to include (default 0).  When
        ``start_lag=1`` the most recent monthly observation (lag 0)
        is skipped.

    Returns
    -------
    X : np.ndarray
        Lag matrix.  ``X[t, 0]`` is lag *start_lag*; ``X[t, k]`` is
        lag *start_lag + k*.

    Raises
    ------
    ValueError
        If *n_lags* < 1.
    """
    if n_lags < 1:
        raise ValueError("n_lags must be >= 1.")

    target_dates = np.sort(
        pd.to_datetime(np.atleast_1d(target_dates)).to_numpy(dtype="datetime64[ns]")
    )
    if "triangle_vintage_date" in regressors.columns:
        X = np.full((len(target_dates), n_lags), np.nan)
        for i, target_date in enumerate(target_dates):
            snapshot = _triangle_vintage_snapshot(
                regressors, pd.Timestamp(target_date), frequency="M"
            )
            if snapshot is None:
                break
            finite_dates = snapshot.loc[
                np.isfinite(snapshot["value"].to_numpy(dtype=float)), "date"
            ]
            if finite_dates.empty:
                continue
            row = _build_lag_matrix(
                pd.Timestamp(finite_dates.max()), snapshot, n_lags, start_lag
            )
            X[i] = row[0]
        else:
            return X

    regressors_sorted = regressors.sort_values("date")
    monthly_dates = pd.to_datetime(regressors_sorted["date"]).to_numpy(
        dtype="datetime64[ns]"
    )
    monthly_values = regressors_sorted["value"].to_numpy(dtype=float)

    valid_monthly = np.isfinite(monthly_values)
    if not valid_monthly.any():
        return np.full((len(target_dates), n_lags), np.nan)

    lag_offsets = np.arange(start_lag, start_lag + n_lags)

    # --- Ragged edge logic ---
    # Match each quarter's data availability to the same month within the quarter.
    # For example, February 2025 anchors February 2024 and November 2024.
    latest_month = pd.Timestamp(monthly_dates[valid_monthly][-1])
    latest_month_end = latest_month + pd.offsets.MonthEnd(0)
    month_within_quarter = ((latest_month_end.month - 1) % 3) + 1  # 1, 2, or 3

    # Vectorized calculation of quarter start for each target date
    target_dates_pd = pd.to_datetime(target_dates)
    quarter_end = (target_dates_pd + pd.offsets.QuarterEnd(0)) - pd.offsets.MonthEnd(0)
    anchor_months = (
        quarter_end
        - pd.offsets.MonthEnd(3 - month_within_quarter)
        + pd.offsets.MonthEnd(0)
    )

    # Use np.searchsorted to align anchor months to available monthly data
    anchor_indices = np.searchsorted(monthly_dates, anchor_months, side="right")
    col_indices = anchor_indices[:, None] - 1 - lag_offsets

    in_range = col_indices >= 0
    safe_indices = np.clip(col_indices, 0, len(monthly_values) - 1)
    X = monthly_values[safe_indices].astype(float)
    X[~in_range] = np.nan
    return X


def _build_quarterly_lag_matrix(
    target_dates: pd.DatetimeIndex | pd.Series | np.ndarray | list | pd.Timestamp,
    regressors: pd.DataFrame,
    n_lags: int,
    start_lag: int = 0,
) -> np.ndarray:
    """Build a ``(T, n_lags)`` quarterly lag matrix.

    Aligns a quarterly regressor with quarterly target dates.  Column 0
    is lag ``start_lag`` (i.e. ``x_{t-start_lag}``) and column ``k`` is
    lag ``start_lag + k``.  Positions where a lag is missing are set
    to ``NaN``.

    Parameters
    ----------
    target_dates : pd.DatetimeIndex | pd.Series | np.ndarray | list | pd.Timestamp
        Quarterly target dates.
    regressors : pd.DataFrame
        Quarterly regressor for a **single** indicator, with ``date``
        and ``value`` columns. An optional ``triangle_vintage_date`` column
        labels vintage snapshots.
    n_lags : int
        Number of quarterly lags (``>= 1``).
    start_lag : int
        Index of the first lag to include (default 0, contemporaneous).

    Returns
    -------
    X : np.ndarray

    Raises
    ------
    ValueError
        If *n_lags* is less than 1.
    """
    if n_lags < 1:
        raise ValueError("n_lags must be >= 1.")

    target_dates = pd.to_datetime(np.atleast_1d(target_dates))
    if "triangle_vintage_date" in regressors.columns:
        X = np.full((len(target_dates), n_lags), np.nan)
        for i, target_date in enumerate(target_dates):
            snapshot = _triangle_vintage_snapshot(
                regressors, pd.Timestamp(target_date), frequency="Q"
            )
            if snapshot is None:
                break
            finite_dates = snapshot.loc[
                np.isfinite(snapshot["value"].to_numpy(dtype=float)), "date"
            ]
            if finite_dates.empty:
                continue
            row = _build_quarterly_lag_matrix(
                pd.Timestamp(finite_dates.max()), snapshot, n_lags, start_lag
            )
            X[i] = row[0]
        else:
            return X

    regressors_sorted = regressors.sort_values("date")
    q_dates = pd.to_datetime(regressors_sorted["date"]).to_numpy(dtype="datetime64[ns]")
    q_values = regressors_sorted["value"].to_numpy(dtype=float)
    finite_dates = q_dates[np.isfinite(q_values)]

    if len(finite_dates) == 0:
        return np.full((len(target_dates), n_lags), np.nan)

    # Align by calendar quarter rather than by the position of the rows.
    # This preserves an omitted or nonfinite interior quarter as a missing lag.
    values_by_quarter = {
        pd.Timestamp(date).to_period("Q"): value
        for date, value in zip(q_dates, q_values)
    }
    first_finite = pd.Timestamp(finite_dates[0]).to_period("Q")
    last_finite = pd.Timestamp(finite_dates[-1]).to_period("Q")
    lag_offsets = range(start_lag, start_lag + n_lags)
    rows = []
    for date in target_dates:
        target_quarter = pd.Timestamp(date).to_period("Q")
        if target_quarter < first_finite:
            rows.append([np.nan] * n_lags)
            continue
        anchor = min(target_quarter, last_finite)
        rows.append(
            [values_by_quarter.get(anchor - lag, np.nan) for lag in lag_offsets]
        )
    X = np.asarray(rows, dtype=float)
    return X


def _triangle_vintage_snapshot(
    regressors: pd.DataFrame,
    target_date: pd.Timestamp | None,
    *,
    frequency: str,
) -> pd.DataFrame | None:
    """Select the vintage whose latest finite date aligns with a target."""
    column = "triangle_vintage_date"
    if column not in regressors.columns:
        return None

    has_vintage = regressors[column].notna()
    blank_vintages = (
        regressors[column].astype("string").str.strip().eq("").fillna(False)
    )
    has_vintage &= ~blank_vintages
    if not has_vintage.any():
        return None

    vintage_dates = pd.to_datetime(
        regressors[column].where(has_vintage), errors="coerce"
    )
    invalid = has_vintage & vintage_dates.isna()
    if invalid.any():
        raise ValueError("triangle_vintage_date must contain valid dates.")

    data = regressors.loc[has_vintage, ["date", "value"]].copy()
    data[column] = vintage_dates.loc[has_vintage].to_numpy()
    data["date"] = pd.to_datetime(data["date"])

    if frequency == "M":
        periods = data["date"].dt.to_period("M")
    elif frequency == "Q":
        periods = data["date"].dt.to_period("Q")
    else:
        raise ValueError("frequency must be 'M' or 'Q'.")

    data["_period"] = periods
    edges: dict[pd.Timestamp, pd.Period] = {}
    for vintage, group in data.groupby(column, sort=True):
        finite_rows = group.loc[np.isfinite(group["value"].to_numpy(dtype=float))]
        if not finite_rows.empty:
            edges[pd.Timestamp(vintage)] = finite_rows["_period"].max()

    if not edges:
        return data.loc[:, ["date", "value"]].iloc[0:0]

    if target_date is None:
        selected_vintage = max(edges)
    else:
        latest_edge = max(edges.values())
        if frequency == "M":
            month_within_quarter = ((latest_edge.month - 1) % 3) + 1
            quarter_start = (
                pd.Timestamp(target_date).to_period("Q").asfreq("M", how="start")
            )
            anchor = quarter_start + month_within_quarter - 1
        else:
            anchor = min(pd.Timestamp(target_date).to_period("Q"), latest_edge)

        candidates = [
            (edge, vintage) for vintage, edge in edges.items() if edge <= anchor
        ]
        if not candidates:
            return data.loc[:, ["date", "value"]].iloc[0:0]
        _, selected_vintage = max(candidates)

    snapshot = data.loc[data[column] == selected_vintage, ["date", "value"]]
    return snapshot.sort_values("date").reset_index(drop=True)


def _build_ar_lag_matrix(y: np.ndarray, n_ar_lags: int) -> np.ndarray:
    """Build a ``(T, n_ar_lags)`` matrix of lagged dependent values.

    Row ``t`` contains ``[y[t-1], y[t-2], ..., y[t-n_ar_lags]]``.
    Entries that fall before the start of the series are ``NaN``.
    Returns an empty ``(T, 0)`` matrix when ``n_ar_lags == 0``.
    """
    if n_ar_lags < 0:
        raise ValueError("n_ar_lags must be >= 0.")
    T = len(y)
    out = np.full((T, n_ar_lags), np.nan)
    for k in range(1, n_ar_lags + 1):
        if k < T:
            out[k:, k - 1] = y[: T - k]
    return out


def _validate_shifts(shifts: list[int] | None) -> list[int]:
    if shifts is None:
        return [0]
    if (
        not isinstance(shifts, list)
        or not shifts
        or not all(isinstance(h, int) for h in shifts)
    ):
        raise ValueError("shifts must be a non-empty list of integers.")
    return shifts


def _shift_slices(size: int, shift: int) -> tuple[slice, slice]:
    """Return overlapping origin and target slices for y[t+shift] ~ X[t]."""
    if abs(shift) >= size:
        raise ValueError(f"shift must be in [{1 - size}, {size - 1}], got {shift}.")
    length = size - abs(shift)
    origin, target = max(-shift, 0), max(shift, 0)
    return slice(origin, origin + length), slice(target, target + length)


def _fit_origin_dates(
    target_dates: np.ndarray, regressors: pd.DataFrame, shifts: list[int]
) -> tuple[pd.DatetimeIndex, dict[int, np.ndarray]]:
    """Map each target to its indicator row, retaining observed leading quarters."""
    dates = pd.DatetimeIndex(target_dates)
    if min(shifts) >= 0:
        return dates, {0: np.arange(len(dates))}

    targets = dates.to_period("Q")
    finite_dates = regressors.loc[np.isfinite(regressors["value"]), "date"]
    observed = pd.DatetimeIndex(finite_dates).to_period("Q").unique()
    quarters = targets.union(observed).unique().sort_values()
    rows = {0: quarters.get_indexer(targets)}
    for shift in shifts:
        if shift < 0:
            needed = targets - shift
            rows[shift] = np.where(
                needed.isin(observed), quarters.get_indexer(needed), -1
            )
    return quarters.to_timestamp(how="end").normalize(), rows


def _shifted_fit_rows(
    shift: int,
    origin_rows: dict[int, np.ndarray],
    x_valid: np.ndarray,
    y_valid: np.ndarray,
    ar_valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select complete indicator, target, and AR rows without closing data gaps."""
    if shift < 0:
        dest = np.flatnonzero(origin_rows[shift] >= 0)
        origin = origin_rows[shift][dest]
        ar = dest
    else:
        source, target = _shift_slices(len(y_valid), shift)
        ar = np.arange(source.start, source.stop)
        origin = origin_rows[0][source]
        dest = np.arange(target.start, target.stop)
    valid = x_valid[origin] & y_valid[dest] & ar_valid[ar]
    if not valid.any():
        raise _InsufficientShiftData(f"No valid observations for shift {shift}.")
    return origin[valid], dest[valid], ar[valid]


class _InsufficientShiftData(ValueError):
    """The training sample cannot support a particular shift."""


def _require_fit_observations(n_obs: int, n_params: int) -> None:
    if n_obs < n_params:
        raise _InsufficientShiftData(
            f"Insufficient observations ({n_obs}) for {n_params} parameters."
        )


_Fit = TypeVar("_Fit")


def _fit_shifts(
    shifts: list[int], fit_one: Callable[[int], _Fit], *, allow_partial: bool
) -> Iterator[tuple[int, _Fit]]:
    skipped = []
    for shift in shifts:
        try:
            fit = fit_one(shift)
        except _InsufficientShiftData as exc:
            if not allow_partial:
                raise
            skipped.append(f"{shift}: {exc}")
            continue
        yield shift, fit
    if skipped:
        message = f"Skipping shifts with insufficient data: {'; '.join(skipped)}"
        if len(skipped) == len(shifts):
            raise _InsufficientShiftData(message)
        warnings.warn(message, RuntimeWarning, stacklevel=3)


def _forecast_ar_lags(
    target: pd.DataFrame, n_lags: int, shift: int, forecast_period: pd.Period
) -> np.ndarray:
    """Return y[min(t, t+shift)-k] for k=1..n_lags, matching the fitted AR lags."""
    if n_lags == 0:
        return np.empty(0)
    last = min(forecast_period, forecast_period - shift) - 1
    quarters = pd.to_datetime(target["date"]).dt.to_period("Q")
    needed = pd.period_range(end=last, periods=n_lags, freq="Q")
    return target.set_index(quarters)["value"].reindex(needed[::-1]).to_numpy(float)


def sample_data(
    n_obs: int = 100,
    n_lags: int = 6,
    alpha: float = 2.0,
    beta_: float = 1.0,
    noise: float = 0.5,
    seed: int = 42,
    shift: int = 0,
    method: str = "exp_almon",
    theta_true: list[float] | np.ndarray | None = None,
    n_ar_lags: int = 0,
    phi_true: list[float] | np.ndarray | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate sample quarterly target and monthly regressor data.

    Generates synthetic data from a specified MIDAS structure.

    The target is generated with a direct-forecast lead relationship:

    ``y[t+h] = alpha + beta * X[t] @ w
              + sum_{k=1..p} phi[k-1] * y[min(t,t+h)-k]
              + noise``,

    where *h* is the *shift* parameter and *p* = ``n_ar_lags``.  When
    ``shift=0`` and ``n_ar_lags=0`` (default) this reduces to the
    contemporaneous ``y[t] ~ X[t]``.

    Parameters
    ----------
    n_obs : int
        Number of quarterly observations (default 100).
    n_lags : int
        Number of monthly lags (default 6).
    alpha : float
        Intercept (default 2.0).
    beta_ : float
        Slope coefficient (default 1.0).
    noise : float
        Noise standard deviation (default 0.5).
    seed : int
        Random seed (default 42).
    shift : int
        Signed target offset in ``y[t+h] ~ X[t]`` (default 0).
        A negative shift uses an indicator from a later quarter.
    method : str
        Weighting scheme used to generate the true weights
        (default ``'exp_almon'``).  Any scheme accepted by
        `get_weights()` is valid.
    theta_true : list[float] | np.ndarray | None
        Weight-shape parameters.  When ``None`` (default), uses
        ``[-0.5, -0.1]``.
    n_ar_lags : int
        Number of autoregressive lags of the dependent variable to
        embed in the DGP (default 0 = no AR term).
    phi_true : list[float] | np.ndarray | None
        AR coefficients of length ``n_ar_lags``.  When ``None`` and
        ``n_ar_lags > 0``, defaults to ``[0.3, -0.1, ...]`` truncated
        / zero-padded to ``n_ar_lags`` entries.  Ignored when
        ``n_ar_lags == 0``.

    Returns
    -------
    target : pd.DataFrame
        Quarterly target with ``date`` and ``value`` columns.
    regressors : pd.DataFrame
        Monthly regressors with ``date`` and ``value`` columns.

    Raises
    ------
    ValueError
        If the requested autoregressive lags, forecast shift, or
        autoregressive coefficient length is invalid for the sample.

    Examples
    --------
    >>> target, regressors = sample_data(n_obs=100, n_lags=6, seed=0)
    >>> from nowcast_midas.midas import MIDAS
    >>> m = MIDAS(n_lags=6).fit(target, regressors)
    """
    from .temporal_weights import get_weights

    if n_ar_lags < 0:
        raise ValueError("n_ar_lags must be >= 0")

    # Set up RNG and constants
    rng = np.random.default_rng(seed)

    # Set default temporal-weight parameters.
    if theta_true is None:
        theta_true = [-0.5, -0.1]
    true_weights = np.asarray(get_weights(method, np.array(theta_true), n_lags))

    # Set default autoregressive coefficients.
    if n_ar_lags > 0:
        if phi_true is None:
            default_phi = np.array([0.3, -0.1])
            phi_arr = np.zeros(n_ar_lags)
            phi_arr[: min(n_ar_lags, len(default_phi))] = default_phi[:n_ar_lags]
            phi_true = phi_arr
        else:
            phi_true = np.asarray(phi_true, dtype=float)
            if len(phi_true) != n_ar_lags:
                raise ValueError(
                    f"phi_true has length {len(phi_true)}, expected {n_ar_lags}."
                )
    else:
        phi_true = np.array([])

    # Build date columns first
    dates_q = pd.date_range("2000-03-31", periods=n_obs, freq="QE")
    dates_m = pd.date_range(
        dates_q[0] - pd.DateOffset(months=n_lags),
        end=dates_q[-1],
        freq="ME",
    )

    # Monthly regressor values (random)
    monthly_vals = rng.standard_normal(len(dates_m))

    # Build lag matrix from monthly values to get X
    regressors_df = pd.DataFrame({"date": dates_m, "value": monthly_vals})
    X = _build_lag_matrix(dates_q, regressors_df, n_lags)

    # Drop rows where X has missing lags
    valid = ~np.any(np.isnan(X), axis=1)
    X = X[valid]
    dates_q = dates_q[valid]

    T = X.shape[0]
    origin, target_rows = _shift_slices(T, shift)
    y = np.empty(T)
    unpaired = slice(target_rows.stop, T) if shift < 0 else slice(0, target_rows.start)
    y[unpaired] = alpha + rng.standard_normal(abs(shift))
    p = n_ar_lags
    if p == 0:
        y[target_rows] = (
            alpha
            + beta_ * (X[origin] @ true_weights)
            + noise * rng.standard_normal(T - abs(shift))
        )
    else:
        warmup = target_rows.start + p
        if warmup >= target_rows.stop:
            raise ValueError(f"n_obs too small for n_ar_lags={p} and shift={shift}.")
        y[target_rows.start : warmup] = alpha + rng.standard_normal(p)
        for t in range(warmup, target_rows.stop):
            i = t - shift
            ar = min(i, t)
            ar_term = float(phi_true @ y[ar - p : ar][::-1])
            y[t] = (
                alpha
                + beta_ * float(X[i] @ true_weights)
                + ar_term
                + noise * float(rng.standard_normal())
            )

    # Assemble DataFrames
    target = pd.DataFrame({"date": dates_q, "value": y})
    regressors = pd.DataFrame({"date": dates_m, "value": monthly_vals})

    return target, regressors


def sample_combo_data(
    n_quarters: int = 60,
    n_lags: int = 6,
    monthly_vars: list[str] | None = None,
    quarterly_vars: list[str] | None = None,
    alpha: float = 1.0,
    betas: dict[str, float] | None = None,
    gammas: dict[str, float] | None = None,
    noise: float = 0.5,
    seed: int = 42,
    method: str = "exp_almon",
    theta_true: list[float] | np.ndarray | None = None,
    shift: int = 0,
    outlier_date: str | pd.Timestamp | None = "2020-06-30",
    outlier_size: float = -25.0,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Generate sample data for the ``MidasCombo`` pipeline.

    Each monthly indicator ``v`` is drawn iid ``N(0, 1)`` and enters the
    target through its own MIDAS DGP; each quarterly indicator ``z``
    enters linearly.  With lead ``h = shift`` the full DGP is:

    ``y[t+h] = alpha + sum_v beta_v * X[v, t] @ w + sum_z gamma_z * Z[z, t]
              + outlier[t+h] + eps``,  with ``eps ~ N(0, noise**2)``.

    The lag weights ``w`` come from ``get_weights()`` with shape parameters
    ``theta_true`` (default ``[-0.5, -0.1]``).

    Parameters
    ----------
    n_quarters : int
        Number of quarterly observations (default 60).
    n_lags : int
        Number of monthly lags used both to build the regressor matrix
        and to generate the DGP weights (default 6).
    monthly_vars : list[str] | None
        Names of the monthly (``ME``) indicators.  Default
        ``['monthly_1', 'monthly_2', 'monthly_3']``.
    quarterly_vars : list[str] | None
        Names of the quarterly (``QE``) indicators.  Default
        ``['quarterly_1']``.
    alpha : float
        DGP intercept (default 1.0).
    betas : dict[str, float] | None
        Per-indicator MIDAS coefficients.  Defaults to
        ``{'PMI': 1.0, 'IP': 0.8, 'GDPM': 0.5}``; any missing entry
        falls back to ``1.0``.
    gammas : dict[str, float] | None
        Per-indicator OLS coefficients for quarterly regressors.
        Defaults to ``{'UNEMP': -0.5}``; missing entries fall back to
        ``1.0``.
    noise : float
        Standard deviation of the Gaussian target noise (default 0.5).
    seed : int
        Random seed (default 42).
    method : str
        Weighting scheme used to generate the true weights.
    theta_true : list[float] | np.ndarray | None
        Forwarded to `get_weights()` to
        produce the true monthly lag weights.
    shift : int
        Forecast lead used to generate the relationship
        ``y[t+h] ~ X[t]`` (default 0 = contemporaneous).  Must satisfy
        ``abs(shift) < n_quarters``. A negative shift uses a later indicator.
    outlier_date : str | pd.Timestamp | None
        Quarter at which to inject a one-off additive shock to the
        target.  Pass ``None`` to skip.  Default ``'2020-06-30'``.
    outlier_size : float
        Size of the additive shock at ``outlier_date`` (default ``-25``).

    Returns
    -------
    target : pd.DataFrame
        Quarterly target in long format with columns
        ``date``, ``variable``, ``frequency``, ``value``.
    regressors : pd.DataFrame
        Monthly and quarterly regressors in the same long format.
    info : dict
        Ground-truth metadata: ``outlier_date``, ``alpha``, ``betas``,
        ``gammas``, ``weights`` (length ``n_lags``), ``noise``,
        ``monthly_vars``, ``quarterly_vars``.

    Raises
    ------
    ValueError
        If the requested shift or outlier date is outside the simulated
        sample, or if autoregressive settings are inconsistent.
    """
    from .temporal_weights import get_weights

    if monthly_vars is None:
        monthly_vars = ["monthly_1", "monthly_2", "monthly_3"]
    if quarterly_vars is None:
        quarterly_vars = ["quarterly_1"]

    default_betas = {"monthly_1": 1.0, "monthly_2": 0.8, "monthly_3": 0.5}
    default_gammas = {"quarterly_1": -0.5}
    betas = {v: (betas or {}).get(v, default_betas.get(v, 1.0)) for v in monthly_vars}
    gammas = {
        v: (gammas or {}).get(v, default_gammas.get(v, 1.0)) for v in quarterly_vars
    }

    if theta_true is None:
        theta_true = [-0.5, -0.1]
    true_weights = np.asarray(get_weights(method, np.array(theta_true), n_lags))

    origin, target_rows = _shift_slices(n_quarters, shift)

    rng = np.random.default_rng(seed)

    n_months = n_quarters * 3 + n_lags  # buffer for the deepest lag
    dates_q = pd.date_range("2010-03-31", periods=n_quarters, freq="QE")
    dates_m = pd.date_range(end=dates_q[-1], periods=n_months, freq="ME")

    # ------------------------------------------------------------------
    # Build monthly regressors (iid N(0,1)) and their per-quarter lag
    # matrices, then the target contribution from each.
    # ------------------------------------------------------------------
    # Signal contribution: regressor entry at row ``t`` drives y[t+shift].
    monthly_data: dict[str, np.ndarray] = {}
    signal = np.full(n_quarters, alpha, dtype=float)
    for v in monthly_vars:
        x_m = rng.standard_normal(n_months)
        monthly_data[v] = x_m
        X = _build_lag_matrix(
            dates_q, pd.DataFrame({"date": dates_m, "value": x_m}), n_lags
        )
        # The leading buffer supplies every monthly lag in X.
        signal += betas[v] * (X @ true_weights)

    quarterly_data: dict[str, np.ndarray] = {}
    for v in quarterly_vars:
        z = rng.standard_normal(n_quarters)
        quarterly_data[v] = z
        signal += gammas[v] * z

    # Target quarters without a matching indicator carry only intercept and noise.
    y = np.empty(n_quarters)
    eps = noise * rng.standard_normal(n_quarters)
    unpaired = (
        slice(target_rows.stop, n_quarters)
        if shift < 0
        else slice(0, target_rows.start)
    )
    y[unpaired] = alpha + noise * rng.standard_normal(abs(shift))
    y[target_rows] = signal[origin] + eps[target_rows]

    # ------------------------------------------------------------------
    # Inject outlier
    # ------------------------------------------------------------------
    outlier_ts: pd.Timestamp | None = None
    if outlier_date is not None:
        outlier_ts = pd.Timestamp(outlier_date)
        idx = np.where(dates_q == outlier_ts)[0]
        if len(idx) == 0:
            raise ValueError(
                f"outlier_date {outlier_ts!r} is not one of the simulated quarters"
            )
        y[int(idx[0])] += outlier_size

    # ------------------------------------------------------------------
    # Assemble long-format DataFrames
    # ------------------------------------------------------------------
    target = pd.DataFrame(
        {
            "date": dates_q,
            "variable": "quarterly_target",
            "frequency": "QE",
            "value": y,
        }
    )
    reg_frames = [
        pd.DataFrame(
            {
                "date": dates_m,
                "variable": v,
                "frequency": "ME",
                "value": monthly_data[v],
            }
        )
        for v in monthly_vars
    ] + [
        pd.DataFrame(
            {
                "date": dates_q,
                "variable": v,
                "frequency": "QE",
                "value": quarterly_data[v],
            }
        )
        for v in quarterly_vars
    ]
    regressors = pd.concat(reg_frames, ignore_index=True)

    info = {
        "outlier_date": outlier_ts,
        "alpha": alpha,
        "betas": betas,
        "gammas": gammas,
        "weights": true_weights,
        "noise": noise,
        "shift": shift,
        "monthly_vars": list(monthly_vars),
        "quarterly_vars": list(quarterly_vars),
    }
    return target, regressors, info


def _build_dummy_matrix(
    target_dates: pd.DatetimeIndex | pd.Series | np.ndarray | list | pd.Timestamp,
    dummy_quarters: list,
    variable_name: str = "quarterly_dummy",
    frequency: str = "QE",
) -> np.ndarray:
    """Build a dummy matrix with one column per specified quarter.

    Parameters
    ----------
    target_dates : pd.DatetimeIndex | pd.Series | np.ndarray | list | pd.Timestamp
        Quarterly target dates.
    dummy_quarters : list
        List of quarters for which dummies should be created.
        Each quarter gets its own column (1 at that date, 0 elsewhere).
    variable_name : str
        Unused, kept for API compat.
    frequency : str
        Unused, kept for API compat.

    Returns
    -------
    D : np.ndarray
        One column per dummy quarter.

    Notes
    -----
    *variable_name* and *frequency* are accepted for compatibility and do not
    affect the returned matrix.
    """
    target_dates = pd.to_datetime(np.atleast_1d(target_dates))
    dummy_quarters = pd.to_datetime(dummy_quarters)

    D = np.zeros((len(target_dates), len(dummy_quarters)))
    for j, dq in enumerate(dummy_quarters):
        D[:, j] = (target_dates == dq).astype(float)
    return D
