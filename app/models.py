"""Prediction helpers for the three policy-status models.

All three models were trained on the same 70% SMOTE-NC training set and take
the same 12 predictors. The FDA-MARS and penalised multinomial logistic models
are reproduced from exported coefficients (see analysis/01_prepare.R), so no R
is needed in the browser. The HGB model is a scikit-learn pickle.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
CLASSES = ["ACT", "SUR", "CAN_LAP"]
NUMERIC = ["INCOME", "PREMIUM", "PS_LAPSE1", "TERM"]
FACTORS = ["SECTOR", "PAYMENT_MODE", "PAYER_GENDER", "PRODUCT_GROUP",
           "PAYER_AGE_GROUP", "PAYER_MARITAL_STATUS", "COMPANY_NAME", "PAYPOINT_NAME"]
FEATURES = NUMERIC + FACTORS

LEVELS = json.loads((HERE / "levels.json").read_text())


def _column_map(columns):
    """Map R model.matrix column names to (variable, level) pairs."""
    mapping = []
    for col in columns:
        if col in NUMERIC:
            mapping.append((col, None))
            continue
        for f in FACTORS:
            if col.startswith(f) and col[len(f):] in LEVELS[f]:
                mapping.append((f, col[len(f):]))
                break
        else:
            raise KeyError(f"cannot map design column {col!r}")
    return mapping


def design_matrix(df, columns):
    """Treatment-coded design matrix matching R's model.matrix (no intercept)."""
    out = np.zeros((len(df), len(columns)))
    for j, (var, level) in enumerate(_column_map(columns)):
        if level is None:
            out[:, j] = df[var].astype(float).to_numpy()
        else:
            out[:, j] = (df[var].astype(str).to_numpy() == level).astype(float)
    return out


class FdaMars:
    """Flexible discriminant analysis with a MARS (earth) regression, ported
    from mda::predict.fda and earth's basis-function evaluation."""

    def __init__(self, path=HERE / "fdamars.json"):
        j = json.loads(Path(path).read_text())
        self.columns = j["namesx"]
        self.dirs = np.array(j["dirs"])            # terms x predictors
        self.cuts = np.array(j["cuts"])
        self.coef = np.array(j["coefficients"])    # terms x responses
        self.theta = np.array(j["theta"])
        self.values = np.array(j["values"])
        self.means = np.array(j["means"])
        self.prior = np.array(j["prior"])
        self.dim = int(j["dimension"])
        self.classes = j["classes"]

    def _basis(self, x):
        bx = np.ones((x.shape[0], self.dirs.shape[0]))
        for t in range(self.dirs.shape[0]):
            for p in np.nonzero(self.dirs[t])[0]:
                d, c = self.dirs[t, p], self.cuts[t, p]
                if d == 1:
                    bx[:, t] *= np.maximum(x[:, p] - c, 0)
                elif d == -1:
                    bx[:, t] *= np.maximum(c - x[:, p], 0)
                elif d == 2:                       # linear (unhinged) term
                    bx[:, t] *= x[:, p]
        return bx

    def predict_proba(self, df):
        x = design_matrix(df, self.columns)
        y = self._basis(x) @ self.coef
        k = self.dim
        y = y @ self.theta[:, :k]
        lam = self.values[:k]
        y = y / (np.sqrt(1 - lam) * np.sqrt(lam))
        d2 = ((y[:, None, :] - self.means[None, :, :k]) ** 2).sum(axis=2)
        p = np.exp(-0.5 * d2) * self.prior
        p = p / p.sum(axis=1, keepdims=True)
        order = [self.classes.index(c) for c in CLASSES]
        return p[:, order]


class PenalisedMultinomial:
    """LASSO multinomial logistic regression (glmnet, lambda.min)."""

    def __init__(self, path=HERE / "mlr.json"):
        j = json.loads(Path(path).read_text())
        self.columns = j["columns"]
        self.intercept = np.array(j["intercept"])
        self.beta = np.array(j["beta"])
        order = [j["classes"].index(c) for c in CLASSES]
        self.intercept, self.beta = self.intercept[order], self.beta[:, order]

    def contributions(self, row, baseline, target):
        """Each input's effect on log-odds(target vs ACT), relative to a baseline policy.

        Exact for this linear model: the per-input terms sum to the difference in
        log-odds between the policy and the baseline.
        """
        x = design_matrix(row, self.columns)[0]
        b = design_matrix(baseline, self.columns)[0]
        d = self.beta[:, CLASSES.index(target)] - self.beta[:, CLASSES.index("ACT")]
        out = {}
        for j, (var, _level) in enumerate(_column_map(self.columns)):
            out[var] = out.get(var, 0.0) + (x[j] - b[j]) * d[j]
        return out

    def predict_proba(self, df):
        eta = design_matrix(df, self.columns) @ self.beta + self.intercept
        eta -= eta.max(axis=1, keepdims=True)
        p = np.exp(eta)
        return p / p.sum(axis=1, keepdims=True)


class HistGradientBoosting:
    def __init__(self, path=HERE / "hgb_model.joblib"):
        import joblib
        import sklearn.ensemble  # noqa: F401  (needed to unpickle; also tells Shinylive to bundle it)
        self.model = joblib.load(path)

    def predict_proba(self, df):
        X = df[FEATURES].copy()
        for c in NUMERIC:
            X[c] = X[c].astype("float64")
        for c in FACTORS:
            X[c] = pd.Categorical(X[c].astype(str), categories=LEVELS[c])
        return self.model.predict_proba(X)
