"""
02_hgb.py - Histogram gradient boosting classifier on the SHARED split.

Trains on train_70perc_SMOTED.rds and scores test_30perc.rds: the same two
files used by FDA-MARS and the penalised multinomial logistic regression.
Uses the tuned hyperparameters from the original report (Table 11).

Run from the cv-site/ folder with the project venv (scikit-learn 1.8.0, the
version bundled in Shinylive's Pyodide, so the pickle loads in the browser):
    .venv/bin/python analysis/02_hgb.py
"""
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyreadr
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance

ROOT = Path("..")
OUT = Path("outputs")
APP = Path("app")
OUT.mkdir(exist_ok=True)
Path("checks").mkdir(exist_ok=True)
APP.mkdir(exist_ok=True)

CLASSES = ["ACT", "SUR", "CAN_LAP"]
NUMERIC = ["INCOME", "PREMIUM", "PS_LAPSE1", "TERM"]
FACTORS = ["SECTOR", "PAYMENT_MODE", "PAYER_GENDER", "PRODUCT_GROUP",
           "PAYER_AGE_GROUP", "PAYER_MARITAL_STATUS", "COMPANY_NAME", "PAYPOINT_NAME"]
FEATURES = NUMERIC + FACTORS


def load(name):
    return next(iter(pyreadr.read_r(str(ROOT / name)).values()))


train = load("train_70perc_SMOTED.rds")
test = load("test_30perc.rds")
print("train", train.shape, "test", test.shape, "sklearn", sklearn.__version__)

# Same factor levels (and order) as R, so app inputs map identically
levels = json.loads((APP / "levels.json").read_text())


def prep(df):
    X = df[FEATURES].copy()
    for c in NUMERIC:
        X[c] = X[c].astype("float64")
    for c in FACTORS:
        X[c] = pd.Categorical(X[c].astype(str), categories=levels[c])
        assert not X[c].isna().any(), c
    return X


X_tr, X_te = prep(train), prep(test)
y_tr = pd.Categorical(train["STATUS"].astype(str), categories=CLASSES).codes
y_te = pd.Categorical(test["STATUS"].astype(str), categories=CLASSES).codes

model = HistGradientBoostingClassifier(
    learning_rate=0.2931,
    l2_regularization=0.4613,
    max_depth=13,
    max_iter=475,
    max_bins=127,
    min_samples_leaf=34,
    categorical_features="from_dtype",
    early_stopping=False,
    random_state=42,
)
t0 = time.time()
model.fit(X_tr, y_tr)
print(f"fit took {time.time() - t0:.1f}s")

proba = model.predict_proba(X_te)
pred = pd.DataFrame(proba, columns=CLASSES)
pred.insert(0, "truth", np.array(CLASSES)[y_te])
pred["pred"] = np.array(CLASSES)[proba.argmax(axis=1)]
pred.to_csv(OUT / "pred_hgb.csv", index=False)
print("test accuracy", (pred["pred"] == pred["truth"]).mean())

# Permutation importance on a stratified test sample (macro F1 drop)
rng = np.random.default_rng(2025)
idx = rng.choice(len(X_te), size=20000, replace=False)
pi = permutation_importance(model, X_te.iloc[idx], y_te[idx], scoring="f1_macro",
                            n_repeats=5, random_state=2025, n_jobs=-1)
imp = pd.DataFrame({"feature": FEATURES, "importance": pi.importances_mean,
                    "sd": pi.importances_std}).sort_values("importance", ascending=False)
imp.to_csv(OUT / "hgb_permutation_importance.csv", index=False)
print(imp)

joblib.dump(model, APP / "hgb_model.joblib", compress=3)
(APP / "hgb_meta.json").write_text(json.dumps(
    {"classes": CLASSES, "features": FEATURES, "sklearn": sklearn.__version__}, indent=2))

# Reference rows to check the app's predictions
ref = test[FEATURES].iloc[:300].copy()
ref[CLASSES] = proba[:300]
ref.to_csv(Path("checks") / "hgb_reference_300.csv", index=False)
print("done")
