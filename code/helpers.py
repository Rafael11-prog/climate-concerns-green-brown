# Shared functions for the notebooks of this project (Requirement 4.9).
# Drafted with Claude Code (Anthropic) and reviewed by the author.

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm

# Paths relative to the repository root, whether the notebook runs from code/ or from the root
ROOT = Path.cwd().parent if Path.cwd().name == "code" else Path.cwd()
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
FIG = ROOT / "figures"


def read_dated(path):
    """Read a CSV whose first column is a date, used as the index."""
    return pd.read_csv(path, index_col=0, parse_dates=True)


def read_processed(name):
    """Read a file of data/processed with its date index."""
    return read_dated(PROC / name)


def load_universe():
    """The stock universe (indexed by ticker) and the lists of green and brown European tickers."""
    universe = pd.read_csv(RAW / "universe.csv").set_index("ticker")
    green = universe.index[universe["group"] == "green_eu"].tolist()
    brown = universe.index[universe["group"] == "brown_eu"].tolist()
    return universe, green, brown


def side_return(rets, members, min_stocks):
    """Equal-weighted daily return of the members (missing if fewer than min_stocks), and the number of stocks."""
    r = rets[members]
    n = r.notna().sum(axis=1)
    return r.mean(axis=1).where(n >= min_stocks), n


def green_minus_brown(rets, green, brown, min_stocks):
    """Green and brown portfolio returns, the green-minus-brown spread, and the number of stocks per side."""
    g, ng = side_return(rets, green, min_stocks)
    b, nb = side_return(rets, brown, min_stocks)
    return g, b, g - b, ng, nb


def delayed_stocks(entry, entry_col):
    """Stocks whose liquidity entry year (entry[entry_col]) is later than the year of their first price."""
    first_year = pd.to_datetime(entry["first_price"]).dt.year
    return entry.index[entry[entry_col].astype(float) > first_year]


def concern_surprises(level, n_calendar_days=None, presample_end="2009-12-31", max_lags=10,
                      criterion="bic", calendar_adjust=True, standardise=True):
    """Standardised one-day-ahead surprises of a daily concern index, without look-ahead.

    Expected concern is an AR(p) of the index on its own past. With calendar_adjust=True (the
    "ar_adjusted" definition of 03_model, section 2b) the model also has day-of-week dummies
    (Monday = reference), the number of calendar days folded into the trading day
    (n_calendar_days, from 02_clean) and a linear trend in years since the first observation.
    With calendar_adjust=False it is the plain AR(p) of 03_model, section 2 ("ar").

    * p is chosen by `criterion` (an attribute of a statsmodels OLS fit, e.g. "bic") among
      1..max_lags, on data up to presample_end only, with the extra regressors in every model.
      Each candidate is fitted on every row available for its own lag order, so the samples
      differ slightly (a model with p lags drops its first p days).
    * For each year Y after presample_end, the model is re-estimated on all data before
      1 January of Y and predicts every day of Y one day ahead.
    * The prediction errors are divided by their standard deviation over all those years
      (standardise=False returns the raw errors, e.g. to standardise pieces built separately).

    Returns (surprises, info): surprises is a Series from the first year after presample_end;
    info = {"lag_order": p, "scores": criterion value for each p,
            "presample_params": coefficients of the extra regressors in the pre-sample model}.
    """
    idx = level.index
    if calendar_adjust:
        exog = pd.DataFrame({day: (idx.day_of_week == k).astype(float)
                             for k, day in enumerate(["tue", "wed", "thu", "fri"], start=1)}, index=idx)
        exog["n_calendar_days"] = n_calendar_days.reindex(idx)
        exog["trend_years"] = (idx - idx[0]).days / 365.25
    else:
        exog = None
    extra = [] if exog is None else list(exog.columns)

    def design(y, p):
        X = sm.add_constant(pd.concat({f"lag{k}": y.shift(k) for k in range(1, p + 1)}, axis=1))
        return X if exog is None else pd.concat([X, exog.reindex(y.index)], axis=1)

    # 1. Lag order on the pre-sample
    pre = level.loc[:presample_end]
    X_pre = design(pre, max_lags)
    scores = {}
    for p in range(1, max_lags + 1):
        cols = ["const"] + [f"lag{k}" for k in range(1, p + 1)] + extra
        d = pd.concat([pre.rename("y"), X_pre[cols]], axis=1).dropna()
        scores[p] = getattr(sm.OLS(d["y"], d.drop(columns="y")).fit(), criterion)
    scores = pd.Series(scores, name=criterion)
    p = int(scores.idxmin())

    # 2. Expanding window: the model for year Y only sees data before 1 January of Y
    d = pd.concat([level.rename("y"), design(level, p)], axis=1).dropna()
    out = []
    for year in range(pd.Timestamp(presample_end).year + 1, idx.max().year + 1):
        train, test = d[d.index.year < year], d[d.index.year == year]
        if len(test):
            fit = sm.OLS(train["y"], train.drop(columns="y")).fit()
            out.append(test["y"] - fit.predict(test.drop(columns="y")))
    raw = pd.concat(out)

    # What the extra regressors pick up in the pre-sample model (reported in 03_model)
    d_pre = d.loc[:presample_end]
    params = sm.OLS(d_pre["y"], d_pre.drop(columns="y")).fit().params[extra]
    info = {"lag_order": p, "scores": scores, "presample_params": params}
    return (raw / raw.std() if standardise else raw), info


# ---- Forecast evaluation (moved from 04_forecast, section 3-4; shared with 04b_extensions) ----

def ols_predict(train, test, cols):
    """OLS of train["target"] on a constant and cols, used to predict test."""
    X = np.column_stack([np.ones(len(train)), train[cols].to_numpy()])
    beta, *_ = np.linalg.lstsq(X, train["target"].to_numpy(), rcond=None)
    return np.column_stack([np.ones(len(test)), test[cols].to_numpy()]) @ beta


def r2_oos(p, model, bench="mean"):
    """Out-of-sample R2 of column `model` of p against column `bench` (Campbell and Thompson, 2008)."""
    return 1 - ((p["y"] - p[model]) ** 2).sum() / ((p["y"] - p[bench]) ** 2).sum()


def nw_tstat(series, *, nw_lags):
    """Mean of a series, its t-statistic and p-value, with Newey-West standard errors."""
    res = sm.OLS(series.to_numpy(), np.ones(len(series))).fit(cov_type="HAC", cov_kwds={"maxlags": nw_lags})
    return res.params[0], res.tvalues[0], res.pvalues[0]


def clark_west(p, small, big, *, nw_lags):
    """Clark-West (2007) one-sided test that the larger nested model forecasts better: (t, p)."""
    f = (p["y"] - p[small]) ** 2 - ((p["y"] - p[big]) ** 2 - (p[small] - p[big]) ** 2)
    _, t, _ = nw_tstat(f, nw_lags=nw_lags)
    return t, 1 - norm.cdf(t)


def diebold_mariano(p, a, b, *, nw_lags):
    """Diebold-Mariano (1995) two-sided test of equal squared-error loss; positive t means b is more accurate."""
    _, t, pval = nw_tstat((p["y"] - p[a]) ** 2 - (p["y"] - p[b]) ** 2, nw_lags=nw_lags)
    return t, pval
