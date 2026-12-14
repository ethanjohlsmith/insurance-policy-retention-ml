# Predicting insurance policy lapse and surrender

**[▶ Try the live app](https://ethanjohlsmith.github.io/insurance-policy-retention-ml/)** · **[Read the report](https://ethanjohlsmith.github.io/insurance-policy-retention-ml/report.html)**

A machine-learning project for a South African insurer. Given a policy's details, which policies will stay **active**, be **cancelled or lapse**, or be **surrendered** (cashed in early)? Knowing this early lets retention teams step in before the policy is lost.

Built as a capstone project for TRG880 (University of Pretoria, 2025).

## At a glance

| | |
|---|---|
| **Data** | 326,696 raw policy records, cleaned to 289,907 |
| **Problem** | Three-class classification with heavy imbalance (66% active / 30% lapsed / 4% surrendered) |
| **Models** | Penalised multinomial logistic regression (LASSO) · FDA-MARS · histogram gradient boosting |
| **Best result** | Gradient boosting: 65% accuracy, 0.53 macro-F1 on a held-out test set of 86,970 policies |
| **Tools** | R (glmnet, mda/earth, tidyverse, yardstick, plotly) · Python (scikit-learn, pandas) · Shiny for Python · Shinylive · Quarto · GitHub Pages |

## What I built

- **A full modelling pipeline.** Cleaning and feature engineering on raw policy data, exploratory analysis, SMOTE-NC rebalancing, and three classifiers compared fairly on one shared train/test split.
- **An interactive scoring app that runs in the browser.** Enter a policy's details and get:
  - each model's probability of each outcome, adjusted to the real-world class mix
  - a plain-English verdict and a suggested retention action
  - the inputs driving the risk, and what-if curves showing how the risk changes with premium, income or term

  There's no server: the models run in your browser with Python compiled to WebAssembly.
- **A readable report.** A short, interactive version of the 44-page capstone report, with hover charts throughout.

## Key findings

- **Gradient boosting was the most accurate overall** (65% accuracy), but it misses most surrenders.
- **The linear and FDA-MARS models are good surrender detectors.** They flag 87–89% of surrenders, at the cost of many false alarms.
- **Product type, policy term and collection point matter most.** Debit-order payment and younger payers go with higher lapse risk. Risk-cover products lean towards surrender. Older payers and those with higher incomes are more likely to stay.
- **Active and lapsed policies are hard to tell apart** with the available data. Behavioural data, such as missed payments, would likely help more than a more complex model.

## Skills demonstrated

Statistical modelling and machine learning · handling class imbalance · model evaluation (macro-F1, balanced accuracy, multi-class AUC) · model interpretation · porting R models to Python · data visualisation · interactive app development · reproducible reporting · web deployment

## Privacy

No individual policy data is published. The site and app use only aggregated counts and fitted model parameters.

---

<details>
<summary>Running it yourself</summary>

Needs R, Quarto and Python 3.14. The analysis scripts read the original project data, which isn't included in this repository.

```bash
./build.sh            # compute metrics, render the site, export the app into docs/
./build.sh --models   # also refit the models first (takes several minutes)
```

`analysis/` holds the modelling scripts, `app/` the Shiny app and exported models, `report.qmd` the report, and `docs/` the built site served by GitHub Pages.

</details>
