# STATS 420 Final Project: Fingerhut Promotion Analysis

Does the Jan 31, 2022 promotion blast affect whether a customer's first order ships within 90 days?

## Data (not included)

The Fingerhut event log is **not in this repository**. Put these two files in the repo folder:

- `export.csv` (~65M rows)
- `event-definitions.csv`

Generated files (`events.parquet`, `accounts.parquet`, `dml_*.csv`, `dml_propensity.parquet`) are also excluded by `.gitignore`.

## Files

| File | Language | What it does |
|---|---|---|
| `explore.R` | R | Finds the Jan 31, 2022 promotion blast, works out who was eligible, compares recipients and non-recipients, and builds `accounts.parquet` (one row per account) |
| `DML.py` | Python | Cross-fitted AIPW (double machine learning) with XGBoost: 5 runs, full and propensity-trimmed samples, plus subgroups. Writes `dml_runs.csv`, `dml_results.csv`, `dml_propensity.parquet` |
| `plot_dml.py` | Python | Makes the figures in `figures/` from the `DML.py` outputs |
| `figures/` | | Forest plot, propensity overlap, and stability across runs |
| `promo_share.png` | | Weekly share of active accounts given a promotion |
| `mimic-option-b/` | R | Earlier work on Option B (obesity paradox on the MIMIC-IV demo); not part of the final analysis |

## How to run

Run from the repo folder, in this order:

1. **R:** `explore.R`. The first run converts `export.csv` to `events.parquet`; uncomment that line once.
   Packages: `DBI`, `duckdb`
2. **Python:** `python DML.py`, then `python plot_dml.py`
   Packages: `duckdb`, `numpy`, `pandas`, `pyarrow`, `xgboost`, `scikit-learn`, `matplotlib`

`DML.py` builds its own dataset from `events.parquet`, so it does not need `accounts.parquet`.

## Setup in brief

- **Treatment:** received a promotion on Jan 31, 2022 (`got_blast`)
- **Outcome:** order shipped within 90 days of Jan 31 (`Y_ship`)
- **Sample:** accounts approved for credit with no order yet, whose journey started on or after Mar 1, 2021 (539,374 accounts)
- **Adjustment set:** pre-blast covariates only (account age, activity, past promotions and catalogs, cart use, phone approval, number of accounts)
