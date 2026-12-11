# STATS 420 Final Project: Fingerhut Promotion Analysis

**Question:** Does the Jan 31, 2022 promotion blast affect whether a customer's first order ships within 90 days?

**Team:** Kasyap Bendapudi, Alex Zhang, Sayalee Damle (UCLA, Fall 2026)

## Data

Not included. Download `export.csv` and `event-definitions.csv` from the course's Option A link and put them in the same folder as the code.

## Files

| File | Language | What it does |
|---|---|---|
| `explore.R` | R | Finds the Jan 31, 2022 promotion blast, works out who was eligible, compares recipients and non-recipients, and builds `accounts.parquet` (one row per account) |
| `DML.py` | Python | Cross-fitted AIPW (double machine learning) with XGBoost: 5 runs, full and propensity-trimmed samples, plus subgroups. Writes `dml_runs.csv`, `dml_results.csv`, `dml_propensity.parquet` |
| `plot_dml.py` | Python | Makes the figures in `figures/` from the `DML.py` outputs |
| `sensitivity.R` | R | Sensitivity analysis: risk ratio, E-values, and leave-one-covariate-out benchmarking |
| `figures/` | | Forest plot, propensity overlap, and stability across runs |
| `dag.png` | | Assumed causal DAG (Figure 1 in the paper) |
| `promo_share.png` | | Weekly share of active accounts given a promotion |
| `mimic-option-b/` | R | Earlier work on Option B (obesity paradox on the MIMIC-IV demo); not part of the final analysis |

## How to run

Run from the repo folder, in this order:

1. **R:** `explore.R`. On the first run only, uncomment the line that converts `export.csv` to `events.parquet`.
   Packages: DBI, duckdb
2. **Python:** `python DML.py`, then `python plot_dml.py`.
   Packages: duckdb, numpy, pandas, pyarrow, xgboost, scikit-learn, matplotlib
3. **R:** `sensitivity.R`.
   Packages: arrow, data.table, xgboost, DBI, duckdb

`DML.py` builds its own dataset from `events.parquet`. `sensitivity.R` needs both `accounts.parquet` (from step 1) and `events.parquet`.

## Setup in brief

- **Treatment:** received a promotion on Jan 31, 2022 (`got_blast`)
- **Outcome:** order shipped within 90 days of Jan 31 (`Y_ship`)
- **Sample:** accounts approved for credit with no order yet, whose journey started on or after Mar 1, 2021, and whose customer had only one account before Jan 31 (537,897 accounts)
- **Adjustment set:** pre-blast covariates only (account age, activity, past promotions and catalogs, cart use, phone approval)
- **Result:** no detectable effect; all confidence intervals include 0
