"""Effect of the Jan 31, 2022 promotion blast on first purchases (Fingerhut).

1. Data preparation: build one row per approved-but-no-order account from the
   raw event log (same logic as section 8 of explore.R).
2. Double machine learning: cross-fitted AIPW with XGBoost nuisance models,
   overall and by pre-blast subgroup, on the full sample and on the
   propensity-trimmed (overlap) sample. Repeated N_RUNS times with different
   fold splits and combined with the median rule of Chernozhukov et al. (2018).

Writes dml_runs.csv (every run), dml_results.csv (median-aggregated) and
dml_propensity.parquet (for plotting; see plot_dml.py).

Run from the project folder:  python DML.py
"""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import KFold, StratifiedKFold

BLAST = "2022-01-31"
CUTOFF = "2021-03-01"   # blast went to accounts whose journey started on/after this date
OUTCOME_DAYS = 90       # outcome: order shipped within this many days of the blast
SEED = 2026
N_RUNS = 5              # DML repetitions with different fold splits (median-aggregated)
TRIM_LO, TRIM_HI = 0.05, 0.95   # propensity range for the trimmed (overlap) analysis

# =============================================================================
# 1. Data preparation
# =============================================================================

con = duckdb.connect()
con.execute("INSTALL icu; LOAD icu;")

# One-time conversion of the raw CSV export
if not Path("events.parquet").exists():
    con.execute("COPY (SELECT * FROM read_csv_auto('export.csv')) "
                "TO 'events.parquet' (FORMAT PARQUET)")

ev = pd.read_csv("event-definitions.csv")
con.register("ev", ev)

NON_CUSTOMER = "('promotion_created', 'catalog_(mail)', 'catalog_(email)_(experian)')"

acc = con.execute(f"""
  WITH base AS (
    SELECT p.*, ev.milestone_number,
           p.event_name NOT IN {NON_CUSTOMER} AS is_cust
    FROM 'events.parquet' p LEFT JOIN ev ON p.ed_id = ev.event_definition_id),
  a AS (
    SELECT account_id, MIN(customer_id) AS customer_id,
      MIN(event_timestamp) AS first_ts,
      MAX(CASE WHEN event_timestamp < '{BLAST}' THEN milestone_number END) AS max_milestone,
      -- pre-blast covariates
      SUM(CASE WHEN event_timestamp < '{BLAST}' AND is_cust THEN 1 ELSE 0 END) AS n_cust_events_before,
      SUM(CASE WHEN event_timestamp >= '2022-01-01' AND event_timestamp < '{BLAST}' AND is_cust
               THEN 1 ELSE 0 END) AS n_cust_events_last30,
      MAX(CASE WHEN event_timestamp < '{BLAST}' AND is_cust THEN event_timestamp END) AS last_cust_before,
      SUM(CASE WHEN event_timestamp < '{BLAST}' AND event_name = 'promotion_created'
               THEN 1 ELSE 0 END) AS n_promos_before,
      SUM(CASE WHEN event_timestamp < '{BLAST}' AND event_name LIKE 'catalog%'
               THEN 1 ELSE 0 END) AS n_catalogs_before,
      MAX(CASE WHEN event_timestamp < '{BLAST}'
               AND event_name IN ('add_to_cart', 'begin_checkout') THEN 1 ELSE 0 END) AS ever_cart,
      MAX(CASE WHEN event_name = 'application_phone_approved' THEN 1 ELSE 0 END) AS phone_approved,
      -- treatment
      MAX(CASE WHEN event_name = 'promotion_created'
               AND CAST(event_timestamp AS DATE) = '{BLAST}' THEN 1 ELSE 0 END) AS got_blast,
      -- outcome ingredient
      MIN(CASE WHEN event_name = 'order_shipped' AND event_timestamp >= '{BLAST}'
               THEN event_timestamp END) AS shipped_ts
    FROM base GROUP BY account_id),
  -- accounts per customer, counting only accounts that existed before the blast
  -- (accounts opened later are post-treatment and must not define the sample)
  c AS (SELECT customer_id,
               COUNT(*) FILTER (WHERE first_ts < '{BLAST}') AS n_accounts_pre
        FROM a GROUP BY customer_id)
  SELECT a.*,
    date_diff('day', a.first_ts, TIMESTAMP '{BLAST}') AS days_since_start,
    date_diff('day', a.last_cust_before, TIMESTAMP '{BLAST}') AS days_inactive_before,
    -- outcome: shipped within OUTCOME_DAYS of the blast (never shipped -> 0)
    COALESCE(date_diff('day', TIMESTAMP '{BLAST}', a.shipped_ts) <= {OUTCOME_DAYS}, FALSE)::INT AS Y_ship
  FROM a JOIN c USING (customer_id)
  WHERE a.max_milestone = 1                -- approved, no order yet
    AND a.first_ts >= '{CUTOFF}'           -- eligible for the blast (positivity)
    AND a.first_ts < '{BLAST}'
    AND c.n_accounts_pre = 1               -- one account per customer (no interference)
  ORDER BY account_id                      -- fixed row order -> reproducible folds
""").df()
con.close()

X = "got_blast"
Y = "Y_ship"

# Back-door adjustment set: pre-blast covariates only. Post-blast variables
# (e.g. the Feb 11 blast, later activity) are mediators/outcomes: never include them.
Z = [
    "days_since_start",       # account age at the blast
    "n_cust_events_before",   # total customer actions before the blast
    "n_cust_events_last30",   # customer actions in January 2022
    "days_inactive_before",   # days since last customer action
    "n_promos_before",        # promotions received before the blast
    "n_catalogs_before",      # catalogs received before the blast
    "ever_cart",              # ever added to cart / began checkout
    "phone_approved",         # approved by phone (vs web)
]
dat = acc[[X, Y, *Z]].astype(float).reset_index(drop=True)

print(f"{len(dat):,} accounts | {dat[X].mean():.1%} treated | "
      f"{dat[Y].mean():.2%} shipped within {OUTCOME_DAYS} days")
print(dat.groupby(X)[Z].mean().T.round(2), "\n")

# =============================================================================
# 2. Double machine learning (cross-fitted AIPW)
# =============================================================================


def clip01(p, eps=1e-3):
    return np.clip(p, eps, 1 - eps)


def cv_xgb(df, outcome, seed):
    """XGBoost classifier with the number of rounds chosen by 5-fold CV."""
    dtrain = xgb.DMatrix(df, label=outcome)
    params = {"objective": "binary:logistic", "eval_metric": "logloss",
              "tree_method": "hist", "seed": seed}
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cv = xgb.cv(params=params, dtrain=dtrain, num_boost_round=1000, folds=folds,
                early_stopping_rounds=10, verbose_eval=False)
    return xgb.train(params, dtrain, num_boost_round=len(cv))


def pred_xgb(model, df_test, do_x=None, X="x"):
    df_test = df_test.copy()
    if do_x is not None:
        df_test[X] = do_x
    return model.predict(xgb.DMatrix(df_test))


def cf_aipw(d, X, Y, Z, K=5, seed=SEED):
    """Cross-fitted AIPW scores and propensities for every row of d."""
    n = len(d)
    scores = np.full(n, np.nan)
    pi_all = np.full(n, np.nan)
    folds = KFold(n_splits=K, shuffle=True, random_state=seed)

    for train_index, test_index in folds.split(d):
        train, test = d.iloc[train_index], d.iloc[test_index]

        # propensity model pi(z) = P(X = 1 | Z = z)
        model_pi = cv_xgb(train[Z], train[X].to_numpy(), seed)
        pi_test = clip01(pred_xgb(model_pi, test[Z]))

        # outcome model mu(x, z) = E[Y | X = x, Z = z]
        train_xz = pd.concat([train[X].rename("x"), train[Z]], axis=1)
        test_xz = pd.concat([test[X].rename("x"), test[Z]], axis=1)
        model_mu = cv_xgb(train_xz, train[Y].to_numpy(), seed)
        mu1_test = pred_xgb(model_mu, test_xz, do_x=1)
        mu0_test = pred_xgb(model_mu, test_xz, do_x=0)

        x_test, y_test = test[X].to_numpy(), test[Y].to_numpy()
        scores[test_index] = (
            (mu1_test - mu0_test)
            + x_test * (y_test - mu1_test) / pi_test
            - (1 - x_test) * (y_test - mu0_test) / (1 - pi_test)
        )
        pi_all[test_index] = pi_test

    return scores, pi_all


# Pre-blast subgroups (ATE in a subgroup = mean of the DML scores within it)
groups = {
    "ever_cart": dat["ever_cart"].astype(int),
    "active_jan": (dat["n_cust_events_last30"] > 0).astype(int),
}
masks = {"all": pd.Series(True, index=dat.index)}
for name, g in groups.items():
    for level in sorted(g.unique()):
        masks[f"{name} = {level}"] = g == level

runs, pis = [], []
for r in range(N_RUNS):
    seed = SEED + r
    print(f"DML run {r + 1}/{N_RUNS} (seed {seed}) ...", flush=True)
    scores, pi = cf_aipw(dat, X, Y, Z, K=5, seed=seed)
    s, pi = pd.Series(scores), pd.Series(pi)
    pis.append(pi)

    # Trimmed: keep only accounts with propensity in [TRIM_LO, TRIM_HI], where
    # treated and untreated accounts both exist (Crump et al. 2009). Weights are
    # then at most 1 / TRIM_LO; the estimate applies to this overlap population.
    samples = {"full": pd.Series(True, index=dat.index),
               "trimmed": pi.between(TRIM_LO, TRIM_HI)}
    for sample, keep in samples.items():
        for group, m in masks.items():
            sg = s[keep & m]
            runs.append({"run": r + 1, "seed": seed, "sample": sample, "group": group,
                         "n": len(sg),
                         "n_untreated": int((dat.loc[sg.index, X] == 0).sum()),
                         "ate": sg.mean(), "se": sg.std(ddof=1) / np.sqrt(len(sg))})

runs = pd.DataFrame(runs)
runs.to_csv("dml_runs.csv", index=False)


def median_aggregate(df):
    """Median rule (Chernozhukov et al. 2018, Def. 3.3): the SE also absorbs
    the spread of estimates across fold splits."""
    ate = df["ate"].median()
    se = np.sqrt(df["se"] ** 2 + (df["ate"] - ate) ** 2).median()
    return pd.Series({"n": int(df["n"].median()),
                      "n_untreated": int(df["n_untreated"].median()),
                      "ate": ate, "se": se,
                      "ci_low": ate - 1.96 * se, "ci_high": ate + 1.96 * se,
                      "ate_min_run": df["ate"].min(), "ate_max_run": df["ate"].max()})


res = (runs.groupby(["sample", "group"], sort=False)
           .apply(median_aggregate, include_groups=False).reset_index())
res.to_csv("dml_results.csv", index=False)

# Propensities averaged over runs, for the overlap plot
pd.DataFrame({"pi": pd.concat(pis, axis=1).mean(axis=1), X: dat[X]}) \
    .to_parquet("dml_propensity.parquet", index=False)

# ---- Print ------------------------------------------------------------------
pp = res.copy()
for col in ["ate", "se", "ci_low", "ci_high", "ate_min_run", "ate_max_run"]:
    pp[col] = (100 * pp[col]).round(2)   # percentage points
print(f"\nEffect of the Jan 31 blast on P(ship within {OUTCOME_DAYS} days), percentage points.")
print(f"Median over {N_RUNS} DML runs; subgroup CIs not adjusted for multiple comparisons.")
for sample in ["full", "trimmed"]:
    label = "Full sample" if sample == "full" else f"Trimmed sample ({TRIM_LO} <= pi <= {TRIM_HI})"
    print(f"\n=== {label} ===")
    print(pp[pp["sample"] == sample].drop(columns="sample").to_string(index=False))
