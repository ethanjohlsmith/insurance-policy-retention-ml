# Policy retention modelling: CV project site

An abridged, web version of the TRG880 capstone report (University of Pretoria, 2025),
built with Quarto. It includes an in-browser Shiny app made with Shinylive, so it can be
hosted on GitHub Pages without a server.

## What is where

| Path | Purpose |
|---|---|
| `index.qmd` | Home page: embeds the app |
| `report.qmd` | The abridged report (reads only `outputs/`) |
| `app/` | Shiny for Python app + exported models (`mlr.json`, `fdamars.json`, `hgb_model.joblib`) |
| `analysis/01_prepare.R` | Scores the **saved** FDA-MARS model (no refit), exports it, refits the penalised MLR, builds EDA aggregates |
| `analysis/02_hgb.py` | Refits the HGB classifier |
| `analysis/03_metrics.R` | Test metrics, confusion matrices and ROC curves for all three models |
| `outputs/` | Saved intermediate results the page is built from |
| `docs/` | The built site (what GitHub Pages serves) |

The analysis scripts read the saved project files from the parent folder
(`train_70perc_SMOTED.rds`, `test_30perc.rds`, `final_FDA_MARS_model.rds`,
`cleaned_selected_data_Ethan.rds`, `clean_selected_collapsed_grouped_Ethan.rds`, `data/data.csv`).

**Shared split.** All three models are trained on `train_70perc_SMOTED.rds` (the
70% training set balanced with SMOTE-NC) and evaluated on `test_30perc.rds`, the
same split the saved FDA-MARS model used. They all take the same 12 predictors.

## Build

Requires R (dplyr, tidyr, plotly, knitr, jsonlite, yardstick, glmnet, mda, earth),
Quarto, and Python 3.14 (for the venv).

```bash
./build.sh            # metrics + render + export the app into docs/
./build.sh --models   # also refit the MLR and HGB first (takes several minutes)
.venv/bin/python -m http.server -d docs 8000   # preview at http://localhost:8000
```

`scikit-learn` is pinned to 1.8.0 because that is the version in Shinylive's
Pyodide. If you upgrade `shinylive`, check the Pyodide scikit-learn version and
rerun `./build.sh --models` so the HGB pickle still loads in the browser.

## Publish on GitHub Pages

1. Put this folder in a GitHub repository (for example `policy-retention`), with
   `docs/` committed.
2. On GitHub, open **Settings → Pages → Build and deployment**, choose **Deploy from a branch**,
   select branch `main` and folder `/docs`, then save.
3. The site appears at `https://<username>.github.io/<repo>/`.

Data note: no row-level policy data is published. The site and app ship only
aggregated counts and fitted model parameters.
