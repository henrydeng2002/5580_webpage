#!/usr/bin/env python3
"""
ets_episode_counts.py

Forecasts monthly NOAA storm-episode counts with exponential smoothing (ETS)
at national and regional level, and compares the forecasts with two
baselines using rolling-origin cross-validation. State series are used only
for descriptive checks (seasonal stability and trend tests).

Data
    ../data/noaa_climate_episodes.csv: one row per NOAA storm episode,
    2000-2025 (a copy of project3/data/noaa_climate_episodes.csv). Only the
    50 states and DC are kept; marine zones, lakes and territories are dropped.

    Only 2007-2025 is used. In 2007 NOAA's grouping of events into episodes
    changed: episodes per year fall from ~16-19k (2000-2006) to ~8-10k, while
    events per episode rise from ~3 to ~6 and total events keep rising. Kept
    in, that break shows up as a large false decline in episode counts. It is
    the same year the damage-reporting rate jumps (DAMAGE_COMPARABLE_PERIOD).

Target
    The number of episodes starting in each region (and, for the checks,
    each state) and calendar month. Months with no episode are explicit
    zeros. Episodes are counted rather than
    events, because one storm can be logged as many events across counties.
    ETS is fitted on log1p(count), which keeps the additive model valid with
    zeros and makes seasonality act proportionally. Forecasts are turned back
    into counts with expm1; that gives a median-like forecast, slightly below
    the mean.

Hierarchy
    Forecast: national (1) -> region (11). The regions are the nine NCEI
    climate regions of the contiguous US, plus Alaska and Hawaii on their own;
    DC is placed in the Northeast. Regions are the bottom level, built by
    summing their states.
    States (51) are not forecast: their series are noisy, ETS only tied
    climatology on them, and they cannot stay in the hierarchy once it is
    split by hazard (state x hazard is too sparse). They remain in the
    seasonal-stability and trend checks.

Models
    ETS            additive error and additive seasonality (period 12); the
                   trend (none / additive / damped additive) is chosen per
                   series by AICc. Same model family as statsforecast's
                   AutoETS(model="AZA").
    ETS_BottomUp   region ETS forecasts summed to national (for regions it
                   equals ETS).
    ETS_MinT       ETS forecasts at all levels reconciled with MinT, using
                   the shrunk covariance of in-sample residuals (Wickramasuriya
                   et al., 2019; Schafer-Strimmer shrinkage). Forecasts below
                   zero are set to zero.
    SeasonalNaive  the same month last year.
    Climatology    the mean of the same month over the last 10 years.

    Reconciliation works on counts, because log1p values do not add up
    across the hierarchy: each series' ETS forecast is back-transformed first.

    statsforecast / hierarchicalforecast are not used: installing them
    downgrades pandas 3 to 2.3 in the shared .venv, which project3 uses.

Validation
    Rolling origin: train through December of year Y, forecast the 12 months
    of Y + 1, for Y + 1 = 2020 to 2025 (6 windows). MAE, RMSE and MASE on the
    count scale; MASE divides by the in-sample MAE of the seasonal naive
    forecast in that window, so MASE < 1 beats last year's same month.

Checks
    Seasonal stability
        STL decomposition (period 12, robust) of every series (national,
        regions and states) on log1p counts. The average seasonal shape of 2007-2014 is compared with
        2018-2025 (correlation and amplitude ratio). For the national series
        and the four busiest states, the full-sample ETS seasonal states are
        plotted by calendar month over time, with their STL plots.
    Count trend
        Mann-Kendall test (Kendall's tau of yearly total against year) and
        Theil-Sen slope for every series (national, regions and states), with
        Benjamini-Hochberg adjusted p-values. A rising count may partly reflect more thorough reporting
        over time, not only more storms.

Outputs (../results/ets/)
    monthly_episode_counts.csv   state x month counts (regions and national
                                 are their sums)
    cv_forecasts.csv             every CV forecast, all models, national
                                 and regions
    cv_metrics_by_series.csv     MAE / RMSE / MASE per series and model
    cv_metrics_summary.csv       the same, averaged by level
    ets_selected_models.csv      ETS trend choice, AICc and smoothing
                                 parameters per series and window, plus the
                                 final full-sample fit (cutoff "final")
    forecast_2026.csv            12-month forecasts for 2026, all models
    seasonal_stability.csv       STL early vs late seasonal-shape comparison,
                                 national, regions and states
    stl_components.csv           STL trend / seasonal / remainder, same series
    trend_tests.csv              Mann-Kendall and Theil-Sen, same series
    plots/                       CV forecasts, STL and seasonal-drift plots

Requires pandas, numpy, scipy, statsmodels and matplotlib.
"""

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.seasonal import STL

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "noaa_climate_episodes.csv"
OUT = HERE.parent / "results" / "ets"
PLOTS = OUT / "plots"

START, END = "2007-01-01", "2025-12-01"   # episode grouping changed in 2007;
                                          # 2026 in the source is partial
SEASON = 12
H = 12                                    # forecast horizon, months
TEST_YEARS = range(2020, 2026)            # one CV window per test year
CLIMATOLOGY_YEARS = 10
EARLY_YEARS, LATE_YEARS = (2007, 2014), (2018, 2025)
N_DETAIL_STATES = 4                       # busiest states plotted in detail

NATIONAL = "UNITED STATES"
# NCEI climate regions, plus Alaska and Hawaii; DC joins the Northeast.
REGIONS = {
    "Northeast": ["CONNECTICUT", "DELAWARE", "DISTRICT OF COLUMBIA", "MAINE",
                  "MARYLAND", "MASSACHUSETTS", "NEW HAMPSHIRE", "NEW JERSEY",
                  "NEW YORK", "PENNSYLVANIA", "RHODE ISLAND", "VERMONT"],
    "Upper Midwest": ["IOWA", "MICHIGAN", "MINNESOTA", "WISCONSIN"],
    "Ohio Valley": ["ILLINOIS", "INDIANA", "KENTUCKY", "MISSOURI", "OHIO",
                    "TENNESSEE", "WEST VIRGINIA"],
    "Southeast": ["ALABAMA", "FLORIDA", "GEORGIA", "NORTH CAROLINA",
                  "SOUTH CAROLINA", "VIRGINIA"],
    "Northern Rockies and Plains": ["MONTANA", "NEBRASKA", "NORTH DAKOTA",
                                    "SOUTH DAKOTA", "WYOMING"],
    "South": ["ARKANSAS", "KANSAS", "LOUISIANA", "MISSISSIPPI", "OKLAHOMA",
              "TEXAS"],
    "Southwest": ["ARIZONA", "COLORADO", "NEW MEXICO", "UTAH"],
    "Northwest": ["IDAHO", "OREGON", "WASHINGTON"],
    "West": ["CALIFORNIA", "NEVADA"],
    "Alaska": ["ALASKA"],
    "Hawaii": ["HAWAII"],
}
STATE_REGION = {s: r for r, states in REGIONS.items() for s in states}
assert len(STATE_REGION) == 51

TREND_OPTIONS = {
    "none": dict(trend=None),
    "additive": dict(trend="add"),
    "damped": dict(trend="add", damped_trend=True),
}
MODELS = ["ETS", "ETS_BottomUp", "ETS_MinT", "SeasonalNaive", "Climatology"]


# ---------------------------------------------------------------- data

def load_state_counts():
    """State x month episode counts, with empty months as zeros."""
    ep = pd.read_csv(DATA, usecols=["STATE", "BEGIN"], parse_dates=["BEGIN"])
    ep = ep[ep["STATE"].isin(STATE_REGION)].copy()
    ep["ds"] = ep["BEGIN"].dt.to_period("M").dt.to_timestamp()
    months = pd.date_range(START, END, freq="MS")
    ep = ep[ep["ds"].between(months[0], months[-1])]
    counts = (ep.groupby(["ds", "STATE"]).size().unstack("STATE")
                .reindex(index=months, columns=sorted(STATE_REGION))
                .fillna(0).astype(int))
    counts.index.name = "ds"
    return counts


def build_series(state_counts):
    """National, region and state series, and the level of each. All three
    levels feed the checks; only national and regions are forecast."""
    regions = sorted(REGIONS)
    region_counts = (state_counts.T.groupby(state_counts.columns.map(STATE_REGION))
                                   .sum().T[regions])
    national = state_counts.sum(axis=1).rename(NATIONAL)
    Y = pd.concat([national, region_counts, state_counts], axis=1)
    levels = pd.Series(["national"] + ["region"] * len(regions)
                       + ["state"] * state_counts.shape[1], index=Y.columns,
                       name="level")
    return Y, levels


def forecast_hierarchy(Y_all, levels):
    """Forecast series (national, then regions) and their summing matrix S:
    regions are the bottom level and national is their sum."""
    regions = list(levels[levels == "region"].index)
    S = np.vstack([np.ones(len(regions)), np.eye(len(regions))])
    return Y_all[[NATIONAL] + regions], S


# ---------------------------------------------------------------- models

def fit_ets(y_counts):
    """Fit each trend option on log1p(counts); return (trend, result) with the
    lowest AICc."""
    y = np.log1p(y_counts.astype(float))
    best_name, best_res, best_aicc = None, None, np.inf
    for name, kw in TREND_OPTIONS.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                res = ETSModel(y, error="add", seasonal="add",
                               seasonal_periods=SEASON, **kw).fit(disp=False)
            except (ValueError, np.linalg.LinAlgError):
                continue
        aicc = res.aicc if np.isfinite(res.aicc) else np.inf
        if best_res is None or aicc < best_aicc:
            best_name, best_res, best_aicc = name, res, aicc
    return best_name, best_res


def ets_summary(res, trend):
    params = dict(zip(res.model.param_names, np.asarray(res.params)))
    return {
        "trend": trend,
        "aicc": res.aicc,
        "alpha": params.get("smoothing_level"),
        "beta": params.get("smoothing_trend"),
        "gamma": params.get("smoothing_seasonal"),
        "phi": params.get("damping_trend"),
    }


def seasonal_naive(y_train):
    return y_train[-SEASON:].astype(float)


def climatology(y_train):
    n = CLIMATOLOGY_YEARS * SEASON
    return y_train[-n:].reshape(CLIMATOLOGY_YEARS, SEASON).mean(axis=0)


def shrunk_covariance(resid):
    """Schafer-Strimmer shrinkage of the residual covariance toward its
    diagonal. resid: (n_series, T). Returns (covariance, shrinkage lambda)."""
    _, T = resid.shape
    r = resid - resid.mean(axis=1, keepdims=True)
    cov = r @ r.T / (T - 1)
    sd = np.sqrt(np.diag(cov))
    sd[sd == 0] = 1.0
    x = r / sd[:, None]
    corr = x @ x.T / (T - 1)
    w = x[:, None, :] * x[None, :, :]
    var_corr = T / (T - 1) ** 3 * ((w - w.mean(axis=2, keepdims=True)) ** 2).sum(axis=2)
    off = ~np.eye(len(cov), dtype=bool)
    lam = float(np.clip(var_corr[off].sum() / (corr[off] ** 2).sum(), 0, 1))
    return lam * np.diag(np.diag(cov)) + (1 - lam) * cov, lam


def reconcile(base, resid, S):
    """Bottom-up and MinT (shrink) reconciliation of base forecasts.
    base: (n_series, H) counts; resid: (n_series, T) in-sample residuals."""
    n_bottom = S.shape[1]
    bottom_up = S @ base[-n_bottom:]
    W, lam = shrunk_covariance(resid)
    Winv = np.linalg.pinv(W)
    P = np.linalg.solve(S.T @ Winv @ S, S.T @ Winv)
    mint = S @ (P @ base)
    return np.clip(bottom_up, 0, None), np.clip(mint, 0, None), lam


def forecast_all(Y, S, cutoff):
    """Fit every series on data through `cutoff` and forecast H months.
    Returns forecasts by model (n_series, H), ETS fit summaries, and lambda."""
    train = Y.loc[:cutoff].to_numpy().T           # (n_series, T)
    assert train.shape[1] % SEASON == 0, "training data must end in December"
    base, resid, fits = [], [], []
    for uid, y in zip(Y.columns, train):
        trend, res = fit_ets(y)
        base.append(np.expm1(res.forecast(H)))
        resid.append(y - np.expm1(res.fittedvalues))
        fits.append({"unique_id": uid, **ets_summary(res, trend)})
    base, resid = np.clip(np.array(base), 0, None), np.array(resid)
    bottom_up, mint, lam = reconcile(base, resid, S)
    fc = {
        "ETS": base,
        "ETS_BottomUp": bottom_up,
        "ETS_MinT": mint,
        "SeasonalNaive": np.array([seasonal_naive(y) for y in train]),
        "Climatology": np.array([climatology(y) for y in train]),
    }
    mase_scale = np.array([np.abs(y[SEASON:] - y[:-SEASON]).mean() for y in train])
    return fc, fits, lam, mase_scale


# ---------------------------------------------------------------- CV

def cross_validate(Y, S, levels):
    rows, fit_rows = [], []
    for year in TEST_YEARS:
        cutoff = pd.Timestamp(f"{year - 1}-12-01")
        test_ds = pd.date_range(f"{year}-01-01", periods=H, freq="MS")
        fc, fits, lam, scale = forecast_all(Y, S, cutoff)
        print(f"  window {year}: MinT shrinkage lambda = {lam:.3f}")
        actual = Y.loc[test_ds].to_numpy().T
        for i, uid in enumerate(Y.columns):
            frame = pd.DataFrame({"unique_id": uid, "level": levels[uid],
                                  "cutoff": cutoff, "ds": test_ds,
                                  "y": actual[i], "mase_scale": scale[i]})
            for m in MODELS:
                frame[m] = fc[m][i]
            rows.append(frame)
        for f in fits:
            fit_rows.append({**f, "level": levels[f["unique_id"]],
                             "cutoff": cutoff.strftime("%Y-%m")})
    return pd.concat(rows, ignore_index=True), pd.DataFrame(fit_rows)


def score(cv):
    long = cv.melt(id_vars=["unique_id", "level", "cutoff", "ds", "y", "mase_scale"],
                   value_vars=MODELS, var_name="model", value_name="yhat")
    long["abs_err"] = (long["yhat"] - long["y"]).abs()
    long["sq_err"] = (long["yhat"] - long["y"]) ** 2
    long["scaled_err"] = long["abs_err"] / long["mase_scale"].replace(0, np.nan)
    by_series = (long.groupby(["level", "unique_id", "model"])
                     .agg(MAE=("abs_err", "mean"), RMSE=("sq_err", "mean"),
                          MASE=("scaled_err", "mean"))
                     .reset_index())
    by_series["RMSE"] = np.sqrt(by_series["RMSE"])

    snaive = by_series[by_series["model"] == "SeasonalNaive"].set_index("unique_id")["MAE"]
    by_series["beats_snaive"] = by_series["MAE"] < by_series["unique_id"].map(snaive)
    summary = (by_series.groupby(["level", "model"])
                        .agg(n_series=("unique_id", "size"), mean_MAE=("MAE", "mean"),
                             mean_RMSE=("RMSE", "mean"), mean_MASE=("MASE", "mean"),
                             median_MASE=("MASE", "median"),
                             share_beats_snaive=("beats_snaive", "mean"))
                        .reset_index())
    level_order = {"national": 0, "region": 1, "state": 2}
    summary = summary.sort_values(["level", "mean_MASE"],
                                  key=lambda s: s.map(level_order) if s.name == "level" else s)
    return by_series, summary


# ---------------------------------------------------------------- checks

def stl_checks(Y, levels):
    """STL of every series; early vs late seasonal shape."""
    comps, stab = [], []
    for uid in Y.columns:
        y = np.log1p(Y[uid].astype(float))
        res = STL(y, period=SEASON, robust=True).fit()
        comps.append(pd.DataFrame({"unique_id": uid, "level": levels[uid],
                                   "ds": Y.index, "log1p_count": y.to_numpy(),
                                   "trend": res.trend.to_numpy(),
                                   "seasonal": res.seasonal.to_numpy(),
                                   "remainder": res.resid.to_numpy()}))
        seas = res.seasonal
        early = seas[str(EARLY_YEARS[0]):str(EARLY_YEARS[1])]
        late = seas[str(LATE_YEARS[0]):str(LATE_YEARS[1])]
        early = early.groupby(early.index.month).mean()
        late = late.groupby(late.index.month).mean()
        amp_early, amp_late = np.ptp(early), np.ptp(late)
        stab.append({
            "unique_id": uid, "level": levels[uid],
            "shape_correlation": np.corrcoef(early, late)[0, 1],
            "amplitude_early": amp_early, "amplitude_late": amp_late,
            "amplitude_ratio": amp_late / amp_early if amp_early > 0 else np.nan,
            "peak_month_early": int(early.idxmax()),
            "peak_month_late": int(late.idxmax()),
        })
    return pd.concat(comps, ignore_index=True), pd.DataFrame(stab)


def trend_tests(Y, levels, final_fits):
    yearly = Y.groupby(Y.index.year).sum()
    years = yearly.index.to_numpy()
    rows = []
    for uid in Y.columns:
        totals = yearly[uid].to_numpy()
        tau, p = stats.kendalltau(years, totals)
        slope, intercept, lo, hi = stats.theilslopes(totals, years)
        med = np.median(totals)
        rows.append({"unique_id": uid, "level": levels[uid],
                     "median_yearly_episodes": med,
                     "kendall_tau": tau, "p_value": p,
                     "theil_sen_slope_per_year": slope,
                     "slope_ci_low": lo, "slope_ci_high": hi,
                     "pct_of_median_per_year": 100 * slope / med if med else np.nan})
    out = pd.DataFrame(rows)
    out["p_value_bh"] = stats.false_discovery_control(out["p_value"].fillna(1))
    # ETS trend choice exists only for forecast series (blank for states)
    trend_choice = final_fits.set_index("unique_id")["trend"]
    out["final_ets_trend"] = out["unique_id"].map(trend_choice)
    return out


# ---------------------------------------------------------------- plots

def plot_cv(cv, ids, path, title):
    n = len(ids)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 3 * nrows), squeeze=False)
    for ax, uid in zip(axes.flat, ids):
        d = cv[cv["unique_id"] == uid].sort_values("ds")
        ax.plot(d["ds"], d["y"], color="black", lw=1.2, label="actual")
        for m, c in [("ETS_MinT", "tab:blue"), ("ETS", "tab:cyan"),
                     ("SeasonalNaive", "tab:orange"), ("Climatology", "tab:green")]:
            ax.plot(d["ds"], d[m], color=c, lw=0.9, label=m)
        ax.set_title(uid, fontsize=9)
        ax.tick_params(labelsize=7)
    for ax in axes.flat[n:]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_series_detail(Y, uid):
    """STL plot and ETS seasonal states by calendar month over time."""
    y = np.log1p(Y[uid].astype(float))
    slug = uid.lower().replace(" ", "_")

    fig = STL(y, period=SEASON, robust=True).fit().plot()
    fig.set_size_inches(10, 7)
    fig.suptitle(f"STL of log1p(monthly episodes): {uid}", y=1.0)
    fig.tight_layout()
    fig.savefig(PLOTS / f"stl_{slug}.png", dpi=120)
    plt.close(fig)

    trend, res = fit_ets(Y[uid])          # fit_ets applies log1p itself
    season = res.states["seasonal"]
    by_month = pd.DataFrame({"year": season.index.year, "month": season.index.month,
                             "s": season.to_numpy()}).pivot(index="year", columns="month",
                                                             values="s")
    fig, ax = plt.subplots(figsize=(10, 5))
    cmap = plt.get_cmap("twilight")
    for m in by_month.columns:
        ax.plot(by_month.index, by_month[m], color=cmap(m / 12), lw=1.2,
                label=pd.Timestamp(2000, m, 1).strftime("%b"))
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_xlabel("year")
    ax.set_ylabel("ETS seasonal state (log1p scale)")
    ax.set_title(f"ETS seasonal states by calendar month: {uid} (trend: {trend})")
    ax.legend(ncol=6, fontsize=7)
    fig.tight_layout()
    fig.savefig(PLOTS / f"ets_seasonal_drift_{slug}.png", dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------- main

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)

    print("Loading episodes ...")
    state_counts = load_state_counts()
    Y_all, levels = build_series(state_counts)
    Y, S = forecast_hierarchy(Y_all, levels)
    (state_counts.reset_index()
                 .melt(id_vars="ds", var_name="state", value_name="episodes")
                 .assign(region=lambda d: d["state"].map(STATE_REGION))
                 [["state", "region", "ds", "episodes"]]
                 .to_csv(OUT / "monthly_episode_counts.csv", index=False))
    print(f"  {len(Y)} months; forecasting {Y.shape[1]} series "
          f"(national + {(levels == 'region').sum()} regions); "
          f"checks also cover {(levels == 'state').sum()} states")

    print("Rolling-origin cross-validation ...")
    cv, cv_fits = cross_validate(Y, S, levels)
    cv.to_csv(OUT / "cv_forecasts.csv", index=False)
    by_series, summary = score(cv)
    by_series.to_csv(OUT / "cv_metrics_by_series.csv", index=False)
    summary.to_csv(OUT / "cv_metrics_summary.csv", index=False)

    print(f"Final fit on {START[:4]}-{END[:4]} and 2026 forecast ...")
    fc, final_fits, lam, _ = forecast_all(Y, S, Y.index[-1])
    ds_2026 = pd.date_range("2026-01-01", periods=H, freq="MS")
    fc_rows = []
    for i, uid in enumerate(Y.columns):
        frame = pd.DataFrame({"unique_id": uid, "level": levels[uid], "ds": ds_2026})
        for m in MODELS:
            frame[m] = fc[m][i]
        fc_rows.append(frame)
    pd.concat(fc_rows, ignore_index=True).to_csv(OUT / "forecast_2026.csv", index=False)
    final_fits = pd.DataFrame(final_fits)
    final_fits["level"] = final_fits["unique_id"].map(levels)
    final_fits["cutoff"] = "final"
    pd.concat([cv_fits, final_fits], ignore_index=True).to_csv(
        OUT / "ets_selected_models.csv", index=False)

    print("Seasonal stability and trend checks ...")
    comps, stability = stl_checks(Y_all, levels)
    comps.to_csv(OUT / "stl_components.csv", index=False)
    stability.to_csv(OUT / "seasonal_stability.csv", index=False)
    trends = trend_tests(Y_all, levels, final_fits)
    trends.to_csv(OUT / "trend_tests.csv", index=False)

    print("Plots ...")
    regions = list(levels[levels == "region"].index)
    plot_cv(cv, [NATIONAL] + regions, PLOTS / "cv_national_regions.png",
            "CV forecasts, national and regions (episodes per month)")
    busiest = list(state_counts.sum().sort_values(ascending=False).index[:N_DETAIL_STATES])
    for uid in [NATIONAL] + busiest:
        plot_series_detail(Y_all, uid)

    # ------------------------------------------------------------ report
    pd.set_option("display.width", 140)
    print("\nCV summary (count scale; MASE < 1 beats seasonal naive):")
    print(summary.round(3).to_string(index=False))
    print("\nETS trend chosen in the final fit, by level:")
    print(pd.crosstab(final_fits["level"], final_fits["trend"]).to_string())
    print(f"\nSeasonal shape, {EARLY_YEARS[0]}-{EARLY_YEARS[1]} vs {LATE_YEARS[0]}-{LATE_YEARS[1]} (STL), by level:")
    print(stability.groupby("level")[["shape_correlation", "amplitude_ratio"]]
                   .median().round(3).to_string())
    sig = trends[trends["p_value_bh"] < 0.05]
    print(f"\nYearly-count trends significant after BH (p < 0.05): {len(sig)} of {len(trends)} "
          f"series ({(sig['theil_sen_slope_per_year'] > 0).sum()} rising, "
          f"{(sig['theil_sen_slope_per_year'] < 0).sum()} falling)")
    print(sig[["level", "unique_id", "pct_of_median_per_year"]]
             .round(1).to_string(index=False))
    nat = trends[trends["unique_id"] == NATIONAL].iloc[0]
    print(f"National: {nat['pct_of_median_per_year']:+.2f}% of median per year, "
          f"tau = {nat['kendall_tau']:.3f}, p = {nat['p_value']:.4f}")
    print(f"\nOutputs written to {OUT}")


if __name__ == "__main__":
    main()
