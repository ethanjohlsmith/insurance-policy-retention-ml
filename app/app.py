"""Policy status scoring app (Shiny for Python, runs in the browser via Shinylive).

Tabs:
  * Score a policy - the same 12 inputs go to all three models, which were trained
    on the same 70% SMOTE-NC training set and evaluated on the same 30% test set.
  * Explore the data - status mix and numeric distributions from pre-aggregated
    counts (no row-level data ships with the app).
"""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from shiny import App, reactive, render, ui

import models

matplotlib.use("agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent
LEVELS = models.LEVELS
CLASSES = models.CLASSES
LABELS = {"ACT": "Active", "SUR": "Surrendered", "CAN_LAP": "Cancelled / lapsed"}
COLORS = {"ACT": "#257de0", "SUR": "#00b894", "CAN_LAP": "#f47230"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

BINS = pd.read_csv(HERE / "eda_numeric_bins.csv")
CATS = pd.read_csv(HERE / "eda_by_status.csv")

NUM_LABELS = {"PREMIUM": "Monthly premium", "INCOME": "Monthly income",
              "TERM": "Policy term (years)", "PS_LAPSE1": "Broker lapse history (%)",
              "PAYER_AGE_AT_COMMENCEMENT": "Payer age at commencement"}
CAT_LABELS = {"PAYMENT_MODE": "Payment mode", "PRODUCT_GROUP": "Product group",
              "PAYER_AGE_GROUP": "Payer age group", "PAYER_GENDER": "Payer gender",
              "PAYER_MARITAL_STATUS": "Payer marital status", "INCOME_GROUP": "Income group"}
MODEL_NAMES = {"mlr": "Penalised multinomial logistic", "fda": "FDA-MARS",
               "hgb": "Histogram gradient boosting"}

PRETTY = {"Otherwise": "Other (≤5% each)", "D": "Divorced", "M": "Married", "S": "Single",
          "W": "Widowed", "UNKNOWN": "Unknown", "RSO": "RSO (stop order)",
          "ADD": "ADD (debit order)", "DSO": "DSO (stop order)"}


def choices(var):
    return {lvl: PRETTY.get(lvl, lvl.title() if lvl.isupper() and len(lvl) > 3 else lvl)
            for lvl in LEVELS[var]}


CSS = """
:root { --ink:#191919; --ink2:#666; --line:#e6e6e6; --accent:#257de0; }
body { background:#fafaf8; color:var(--ink); }
.card { border:1px solid var(--line); border-radius:10px; box-shadow:none; }
.card-header { background:transparent; font-weight:600; border-bottom:1px solid var(--line); }
.prob-row { display:grid; grid-template-columns: 9.5rem 1fr 3.6rem; gap:.6rem;
            align-items:center; margin:.35rem 0; font-size:.92rem; }
.prob-track { background:#f0f0ee; height:14px; border-radius:4px; overflow:hidden; }
.prob-fill { height:100%; border-radius:0 4px 4px 0; }
.prob-val { text-align:right; font-variant-numeric: tabular-nums; }
.model-block { padding:.4rem 0 .9rem; border-bottom:1px solid var(--line); }
.model-block:last-child { border-bottom:none; }
.model-title { display:flex; justify-content:space-between; align-items:baseline; margin-bottom:.2rem; }
.model-title h6 { margin:0; font-weight:600; }
.verdict { font-size:.85rem; color:var(--ink2); }
.verdict b { color:var(--ink); }
.note { color:var(--ink2); font-size:.85rem; }
.swatch { display:inline-block; width:.7rem; height:.7rem; border-radius:2px; margin-right:.35rem; vertical-align:-1px; }
"""

score_inputs = ui.sidebar(
    ui.h6("Policy"),
    ui.input_select("PRODUCT_GROUP", "Product group", choices("PRODUCT_GROUP"), selected="FUNERAL"),
    ui.input_select("PAYMENT_MODE", "Payment mode", choices("PAYMENT_MODE"), selected="RSO"),
    ui.input_numeric("PREMIUM", "Monthly premium (R)", 162, min=0, step=10),
    ui.input_numeric("TERM", "Term (years)", 99, min=1, max=99),
    ui.h6("Payer"),
    ui.input_numeric("INCOME", "Monthly income (R)", 2850, min=0, step=100),
    ui.input_select("PAYER_AGE_GROUP", "Age at commencement", choices("PAYER_AGE_GROUP"), selected="26-35"),
    ui.input_select("PAYER_GENDER", "Gender", choices("PAYER_GENDER"), selected="FEMALE"),
    ui.input_select("PAYER_MARITAL_STATUS", "Marital status", choices("PAYER_MARITAL_STATUS"), selected="S"),
    ui.input_select("SECTOR", "Occupation sector", choices("SECTOR"),
                    selected="PROFESSIONAL/ENGINEERING/TECHNICAL"),
    ui.h6("Distribution"),
    ui.input_select("COMPANY_NAME", "Employer", choices("COMPANY_NAME"), selected="COMP19"),
    ui.input_select("PAYPOINT_NAME", "Paypoint", choices("PAYPOINT_NAME"), selected="PAYPOINT224"),
    ui.input_slider("PS_LAPSE1", "Broker lapse history (%)", 50, 100, 78.6, step=0.1),
    width=320,
)

app_ui = ui.page_navbar(
    ui.nav_panel(
        "Score a policy",
        ui.layout_sidebar(
            score_inputs,
            ui.layout_columns(
                ui.card(ui.card_header("Predicted status probabilities"),
                        ui.output_ui("scores"),
                        ui.p("All three models share one training set (70%, SMOTE-NC balanced) "
                             "and one held-out test set (30%). Because training was balanced, "
                             "probabilities are relative to equal class priors, not the "
                             "portfolio mix (66% active).", class_="note")),
                ui.card(ui.card_header("Where this policy sits"),
                        ui.output_plot("context_plot", height="300px", fill=False),
                        ui.output_ui("context_note")),
                col_widths=[7, 5],
            ),
        ),
    ),
    ui.nav_panel(
        "Explore the data",
        ui.layout_sidebar(
            ui.sidebar(
                ui.input_radio_buttons("explore_kind", "View",
                                       {"num": "Numeric distribution", "cat": "Status mix by category"}),
                ui.panel_conditional("input.explore_kind === 'num'",
                    ui.input_select("num_var", "Variable", NUM_LABELS),
                    ui.input_slider("bin_width", "Bin width (multiples of base bin)", 1, 10, 2),
                    ui.input_switch("normalise", "Share within each status", True)),
                ui.panel_conditional("input.explore_kind === 'cat'",
                    ui.input_select("cat_var", "Variable", CAT_LABELS)),
                ui.p("Counts come from the cleaned modelling data (289,907 policies). "
                     "Numeric views are clipped to the range shown.", class_="note"),
                width=300,
            ),
            ui.card(ui.output_plot("explore_plot", height="460px", fill=False)),
        ),
    ),
    title="Policy retention scoring",
    header=ui.tags.style(CSS),
    fillable=False,
)


def style_axes(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def server(input, output, session):
    fitted = {}

    def get_models():
        if not fitted:
            fitted["mlr"] = models.PenalisedMultinomial()
            fitted["fda"] = models.FdaMars()
            fitted["hgb"] = models.HistGradientBoosting()
        return fitted

    @reactive.calc
    def policy():
        row = {}
        for v in models.NUMERIC:
            val = input[v]()
            row[v] = float(val) if val is not None else np.nan
        for v in models.FACTORS:
            row[v] = input[v]()
        return pd.DataFrame([row])

    @reactive.calc
    def probabilities():
        df = policy()
        if df[models.NUMERIC].isna().any(axis=None):
            return None
        return {k: m.predict_proba(df)[0] for k, m in get_models().items()}

    @render.ui
    def scores():
        probs = probabilities()
        if probs is None:
            return ui.p("Enter a value for every numeric input.", class_="note")
        blocks = []
        for key in ("mlr", "fda", "hgb"):
            p = probs[key]
            top = CLASSES[int(np.argmax(p))]
            rows = [ui.div(
                ui.span(ui.span(class_="swatch", style=f"background:{COLORS[c]}"), LABELS[c]),
                ui.div(ui.div(class_="prob-fill",
                              style=f"width:{100 * p[i]:.1f}%;background:{COLORS[c]}"),
                       class_="prob-track"),
                ui.span(f"{100 * p[i]:.1f}%", class_="prob-val"),
                class_="prob-row") for i, c in enumerate(CLASSES)]
            blocks.append(ui.div(
                ui.div(ui.tags.h6(MODEL_NAMES[key]),
                       ui.span("Most likely: ", ui.tags.b(LABELS[top]), class_="verdict"),
                       class_="model-title"),
                *rows, class_="model-block"))
        return ui.div(*blocks)

    @render.plot
    def context_plot():
        var = "PREMIUM"
        value = input.PREMIUM()
        d = BINS[BINS.variable == var].copy()
        d = d[d.hi <= 600]
        tot = d.groupby("lo", as_index=False)["n"].sum()
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.bar(tot.lo, tot.n, width=(tot.lo.diff().median() or 10) * 0.85, align="edge",
               color="#b6d5f8", linewidth=0)
        if value is not None:
            ax.axvline(value, color=INK, linewidth=1.5)
            ax.annotate("this policy", (value, ax.get_ylim()[1] * 0.92), xytext=(5, 0),
                        textcoords="offset points", fontsize=9, color=INK)
        ax.set_xlabel("Monthly premium (R)", fontsize=9, color=INK2)
        ax.set_ylabel("Policies", fontsize=9, color=INK2)
        style_axes(ax)
        fig.tight_layout()
        return fig

    @render.ui
    def context_note():
        v = input.PREMIUM()
        if v is None:
            return None
        d = BINS[BINS.variable == "PREMIUM"]
        tot = d.groupby(["lo", "hi"], as_index=False)["n"].sum()
        below = tot.loc[tot.hi <= v, "n"].sum()
        part = tot[(tot.lo <= v) & (tot.hi > v)]
        below += float((part.n * (v - part.lo) / (part.hi - part.lo)).sum())
        share = below / tot.n.sum()
        return ui.p(f"About {100 * share:.0f}% of policies have a lower premium.", class_="note")

    @render.plot
    def explore_plot():
        fig, ax = plt.subplots(figsize=(8, 4.4))
        if input.explore_kind() == "num":
            var = input.num_var()
            d = BINS[BINS.variable == var].copy()
            w = input.bin_width()
            d["grp"] = (d["bin"] - 1) // w
            g = d.groupby(["grp", "STATUS"], as_index=False).agg(lo=("lo", "min"), hi=("hi", "max"), n=("n", "sum"))
            for c in CLASSES:
                s = g[g.STATUS == c].sort_values("lo")
                y = s.n / s.n.sum() * 100 if input.normalise() else s.n
                xs = np.append(s.lo.to_numpy(), s.hi.to_numpy()[-1])
                ax.stairs(y.to_numpy(), xs, color=COLORS[c], linewidth=2, label=LABELS[c])
            ax.set_xlabel(NUM_LABELS[var], fontsize=10, color=INK2)
            ax.set_ylabel("% of status" if input.normalise() else "Policies", fontsize=10, color=INK2)
            ax.legend(frameon=False, fontsize=9, loc="upper right")
        else:
            var = input.cat_var()
            d = CATS[CATS.variable == var]
            order = d.groupby("level")["group_n"].first().sort_values(ascending=False).index.tolist()
            if var in ("PAYER_AGE_GROUP", "INCOME_GROUP"):
                order = list(dict.fromkeys(d.level))
                if var == "INCOME_GROUP":
                    order = ["<1k", "1k-5k", "5k-10k", "10k-20k", "20k-50k", "50k+"]
            left = np.zeros(len(order))
            for c in CLASSES:
                vals = np.array([d[(d.level == lv) & (d.STATUS == c)].pct.sum() for lv in order])
                ax.barh(order, vals, left=left, color=COLORS[c], label=LABELS[c],
                        edgecolor="white", linewidth=2, height=0.7)
                left += vals
            sizes = d.groupby("level")["group_n"].first()
            for i, lv in enumerate(order):
                ax.annotate(f"n={sizes[lv]:,}", (101, i), va="center", fontsize=8, color=INK2,
                            annotation_clip=False)
            ax.invert_yaxis()
            ax.set_xlim(0, 100)
            ax.set_xlabel("% of policies in group", fontsize=10, color=INK2)
            ax.legend(frameon=False, fontsize=9, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0))
            ax.grid(axis="x", color=GRID)
        style_axes(ax)
        fig.tight_layout()
        return fig


app = App(app_ui, server)
