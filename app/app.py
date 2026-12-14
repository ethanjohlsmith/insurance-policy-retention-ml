"""Policy retention scoring app (Shiny for Python, runs in the browser via Shinylive).

All three models were trained on the same 70% SMOTE-NC-balanced training set and
evaluated on the same 30% test set, using the same 12 predictors.

Tabs:
  * Score a policy - probabilities from all three models, an agreement headline,
    an illustrative action, the inputs driving the result, and what-if curves.
  * Explore the data - status mix and distributions from pre-aggregated counts
    (no row-level data ships with the app).
  * About - how to read the numbers.
"""
import json
from pathlib import Path
from urllib.parse import parse_qs, urlencode

import numpy as np
import pandas as pd
from shiny import App, reactive, render, ui

import models
import svgcharts as sc

HERE = Path(__file__).parent
LEVELS = models.LEVELS
CLASSES = models.CLASSES                      # ["ACT", "SUR", "CAN_LAP"]
CONST = json.loads((HERE / "app_constants.json").read_text())
PRIORS = np.array([CONST["priors"][k] for k in CLASSES])
BASELINE = {k: v for k, v in CONST["presets"]["typical_funeral"].items() if k != "n"}
RANGES = CONST["ranges"]

BINS = pd.read_csv(HERE / "eda_numeric_bins.csv")
CATS = pd.read_csv(HERE / "eda_by_status.csv")

LABELS = {"ACT": "Active", "SUR": "Surrendered", "CAN_LAP": "Cancelled / lapsed"}
SHOW_ORDER = ["ACT", "CAN_LAP", "SUR"]
COLORS = {"ACT": "#257de0", "CAN_LAP": "#f47230", "SUR": "#00b894"}
MODEL_NAMES = {"mlr": "Penalised multinomial logistic", "fda": "FDA-MARS",
               "hgb": "Histogram gradient boosting"}
MODEL_SHORT = {"mlr": "Penalised MLR", "fda": "FDA-MARS", "hgb": "HGB"}
MODEL_COLORS = {"mlr": "#6a4ce2", "fda": "#ee7fac", "hgb": "#008a17"}

VAR_LABELS = {"INCOME": "Monthly income", "PREMIUM": "Monthly premium", "TERM": "Term",
              "PS_LAPSE1": "Broker lapse history", "SECTOR": "Occupation sector",
              "PAYMENT_MODE": "Payment mode", "PAYER_GENDER": "Gender", "PRODUCT_GROUP": "Product",
              "PAYER_AGE_GROUP": "Age at commencement", "PAYER_MARITAL_STATUS": "Marital status",
              "COMPANY_NAME": "Employer", "PAYPOINT_NAME": "Paypoint"}
NUM_UNITS = {"INCOME": ("R", ""), "PREMIUM": ("R", ""), "TERM": ("", " yrs"), "PS_LAPSE1": ("", "%")}

PRETTY = {"Otherwise": "Other (small groups)", "D": "Divorced", "M": "Married", "S": "Single",
          "W": "Widowed", "UNKNOWN": "Unknown", "RSO": "RSO: stop order (type 2)",
          "ADD": "ADD: debit order", "DSO": "DSO: stop order (type 2)", "COMP19": "Company 19",
          "FEMALE": "Female", "MALE": "Male", "FUNERAL": "Funeral", "RISK": "Risk", "INVEST": "Investment"}
SHORT = {"RSO": "RSO", "ADD": "debit order", "DSO": "DSO", "Otherwise": "other", "COMP19": "Company 19",
         "D": "divorced", "M": "married", "S": "single", "W": "widowed", "UNKNOWN": "unknown"}

PRESETS = {
    "typical_funeral": "Typical funeral policy",
    "young_risk_debit": "Young payer, risk cover, debit order",
    "risk_rso_mid": "Mid-career, risk cover, stop order",
    "older_invest_rso": "Older investor, stop order",
}
SCORES_NOTE = {k: f"test macro-F1 {CONST['metrics'][k]['macro_f1']:.2f}" for k in MODEL_NAMES}


def choices(var):
    out = {}
    for lvl in LEVELS[var]:
        if lvl in PRETTY:
            out[lvl] = PRETTY[lvl]
        elif lvl.startswith("PAYPOINT"):
            out[lvl] = "Paypoint " + lvl[8:]
        elif "/" in lvl:
            out[lvl] = lvl.title().replace("/", " / ")
        else:
            out[lvl] = lvl
    return out


def short_level(var, lvl):
    if lvl in SHORT:
        return SHORT[lvl]
    return choices(var).get(lvl, lvl).split(":")[0]


def info(label, tip):
    return ui.span(label, " ", ui.tooltip(ui.span("ⓘ", class_="info", tabindex="0"), tip))


def realworld(p):
    """Re-weight balanced-training probabilities to the portfolio's real class mix."""
    q = p * PRIORS * len(PRIORS)
    return q / q.sum(axis=-1, keepdims=True)


def percentile(var, value):
    d = BINS[BINS.variable == var].groupby(["lo", "hi"], as_index=False)["n"].sum()
    below = d.loc[d.hi <= value, "n"].sum()
    part = d[(d.lo <= value) & (d.hi > value)]
    below += float((part.n * (value - part.lo) / (part.hi - part.lo)).sum())
    return 100 * below / d.n.sum()


def fmt_num(var, v):
    pre, post = NUM_UNITS[var]
    return f"{pre}{v:,.0f}{post}" if var != "PS_LAPSE1" else f"{v:.1f}%"


def choices_any(var, lvl):
    """Readable label for EDA levels, which use the uncollapsed categories."""
    extra = {"ASO": "ASO: stop order (type 1)", "PLS": "PLS (unknown mode)", "HEALTH": "Health",
             "UNKNOWN": "Unknown"}
    if var in LEVELS and lvl in LEVELS[var]:
        return choices(var)[lvl]
    return extra.get(lvl, PRETTY.get(lvl, lvl.title()))


# ----------------------------------------------------------------------------- UI
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Source+Serif+4:opsz,wght@8..60,600&display=swap');
:root { --ink:#191919; --ink2:#666; --line:#e6e6e6; --bg:#fafaf8; }
body { background:var(--bg); color:var(--ink); font-family:Inter, system-ui, sans-serif; font-size:15px; }
.navbar { background:var(--bg) !important; border-bottom:1px solid var(--line); }
.navbar-brand { font-family:'Source Serif 4', Georgia, serif; font-weight:600; }
.card { border:1px solid var(--line); border-radius:10px; box-shadow:none; background:#fff; }
.card-header { background:transparent; font-weight:600; border-bottom:1px solid var(--line); }
.bslib-sidebar-layout > .sidebar { background:#fff; }
.info { color:#1b64be; cursor:help; font-size:.85em; }
.note { color:var(--ink2); font-size:.84rem; margin:0; }
.swatch { display:inline-block; width:.7rem; height:.7rem; border-radius:2px; margin-right:.35rem; vertical-align:-1px; }
.html-legend { display:flex; flex-wrap:wrap; gap:1rem; font-size:.84rem; color:#444; margin:.2rem 0 .4rem; }
.presets { display:flex; flex-wrap:wrap; gap:.5rem; align-items:center; margin-bottom:1rem; }
.presets .btn { border-radius:999px; font-size:.85rem; padding:.25rem .8rem; background:#fff; border:1px solid #cfcfcf; color:var(--ink); }
.presets .btn:hover { border-color:var(--ink); }
.headline { font-family:'Source Serif 4', Georgia, serif; font-size:1.35rem; line-height:1.3; margin:0 0 .4rem; }
.action { display:flex; gap:.8rem; align-items:flex-start; border-top:1px solid var(--line); padding-top:.7rem; margin-top:.4rem; }
.action-level { font-weight:600; white-space:nowrap; }
.dots { letter-spacing:2px; color:var(--ink); }
.prob-row { display:grid; grid-template-columns: 8.8rem 1fr 3.4rem; gap:.6rem; align-items:center; margin:.3rem 0; font-size:.9rem; }
.prob-track { background:#f0f0ee; height:14px; border-radius:4px; overflow:hidden; }
.prob-fill { height:100%; border-radius:0 4px 4px 0; }
.prob-val { text-align:right; font-variant-numeric:tabular-nums; }
.model-block { padding:.35rem 0 .8rem; border-bottom:1px solid var(--line); }
.model-block:last-of-type { border-bottom:none; }
.model-title { display:flex; justify-content:space-between; align-items:baseline; gap:.5rem; flex-wrap:wrap; }
.model-title h6 { margin:0; font-weight:600; }
.model-meta { font-size:.78rem; color:var(--ink2); }
.contrib { display:grid; grid-template-columns: minmax(9rem, 1.4fr) 2fr 3.4rem; gap:.6rem; align-items:center; margin:.35rem 0; font-size:.88rem; }
.contrib-track { position:relative; height:14px; }
.contrib-track::before { content:''; position:absolute; left:50%; top:-3px; bottom:-3px; border-left:1px solid #bdbdbd; }
.contrib-bar { position:absolute; top:0; height:14px; border-radius:3px; }
.contrib-val { text-align:right; font-variant-numeric:tabular-nums; color:var(--ink2); }
.contrib-axis { display:grid; grid-template-columns: minmax(9rem, 1.4fr) 2fr 3.4rem; gap:.6rem; font-size:.75rem; color:var(--ink2); }
.contrib-axis div:nth-child(2) { display:flex; justify-content:space-between; }
.contrib-axis div:nth-child(3) { text-align:right; }
.pct-row { margin:.5rem 0 .9rem; font-size:.9rem; }
.pct-track { position:relative; height:8px; background:linear-gradient(90deg,#e8f1fc,#9dc8f7); border-radius:4px; margin-top:.35rem; }
.pct-mark { position:absolute; top:-4px; width:3px; height:16px; background:var(--ink); border-radius:2px; }
.stack-row { display:grid; grid-template-columns: 11rem 1fr 4.6rem; gap:.6rem; align-items:center; margin:.35rem 0; font-size:.88rem; }
.stack { display:flex; height:22px; gap:2px; }
.seg { color:#fff; font-size:.75rem; text-align:center; line-height:22px; overflow:hidden; }
.seg:first-child { border-radius:4px 0 0 4px; } .seg:last-child { border-radius:0 4px 4px 0; }
.row-n { color:var(--ink2); font-size:.78rem; }
.share-out { font-size:.78rem; color:var(--ink2); word-break:break-all; margin-top:.35rem; }
@media (max-width: 576px) {
  .prob-row { grid-template-columns: 7rem 1fr 3rem; }
  .contrib, .contrib-axis { grid-template-columns: 7.5rem 1fr 3rem; }
  .stack-row { grid-template-columns: 6.5rem 1fr 3.8rem; }
  .headline { font-size:1.15rem; }
}
"""

JS = """
$(document).on('shiny:sessioninitialized', function() {
  var s = '';
  try { s = window.top.location.search; } catch (e) { s = window.location.search; }
  Shiny.setInputValue('url_params', s || '', {priority: 'event'});
});
Shiny.addCustomMessageHandler('share_link', function(msg) {
  var w = window; try { void window.top.location.href; w = window.top; } catch (e) {}
  var url = w.location.origin + w.location.pathname + '?' + msg.query;
  try { w.history.replaceState(null, '', url); } catch (e) {}
  var out = document.getElementById('share_out');
  var done = function(ok) { if (out) out.textContent = (ok ? 'Link copied: ' : 'Copy this link: ') + url; };
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(url).then(function(){ done(true); }, function(){ done(false); });
  } else { done(false); }
});
"""

core_inputs = [
    ui.input_select("PRODUCT_GROUP", info("Product", "Funeral, risk (life or disability cover), investment, "
                    "or other product codes."), choices("PRODUCT_GROUP"), selected=BASELINE["PRODUCT_GROUP"]),
    ui.input_select("PAYMENT_MODE", info("Payment mode", "ADD is a debit order from the payer's bank. "
                    "RSO and DSO are stop orders deducted from salary by the employer."),
                    choices("PAYMENT_MODE"), selected=BASELINE["PAYMENT_MODE"]),
    ui.input_numeric("PREMIUM", "Monthly premium (R)", BASELINE["PREMIUM"], min=0, step=10),
    ui.input_numeric("TERM", info("Term (years)", "Funeral policies are usually whole-life, recorded as 99 years."),
                     BASELINE["TERM"], min=1, max=99),
    ui.input_numeric("INCOME", "Payer's monthly income (R)", BASELINE["INCOME"], min=0, step=100),
    ui.input_select("PAYER_AGE_GROUP", "Payer's age when the policy started", choices("PAYER_AGE_GROUP"),
                    selected=BASELINE["PAYER_AGE_GROUP"]),
]
more_inputs = [
    ui.input_select("PAYER_GENDER", "Gender", choices("PAYER_GENDER"), selected=BASELINE["PAYER_GENDER"]),
    ui.input_select("PAYER_MARITAL_STATUS", "Marital status", choices("PAYER_MARITAL_STATUS"),
                    selected=BASELINE["PAYER_MARITAL_STATUS"]),
    ui.input_select("SECTOR", info("Occupation sector", "Grouped from free-text occupations with a "
                    "sentence-embedding model and clustering."), choices("SECTOR"), selected=BASELINE["SECTOR"]),
    ui.input_select("COMPANY_NAME", info("Employer", "Only the largest employer is kept; the rest are "
                    "grouped as 'Other'."), choices("COMPANY_NAME"), selected=BASELINE["COMPANY_NAME"]),
    ui.input_select("PAYPOINT_NAME", info("Paypoint", "Where premiums are collected. The five largest are "
                    "kept; the rest are grouped as 'Other'."), choices("PAYPOINT_NAME"),
                    selected=BASELINE["PAYPOINT_NAME"]),
    ui.input_slider("PS_LAPSE1", info("Broker lapse history (%)", "A score for the selling broker's past "
                    "policies; higher is better."), 50, 100, BASELINE["PS_LAPSE1"], step=0.1),
]

sidebar = ui.sidebar(
    ui.h6("Policy and payer"),
    *core_inputs,
    ui.accordion(ui.accordion_panel("More details", *more_inputs), open=False),
    ui.hr(),
    ui.input_switch("realworld", info("Real-world probabilities", "The models were trained on balanced "
                    "classes, so their raw output treats each status as equally common. On: re-weighted to "
                    "the real mix (66% active, 30% lapsed, 4% surrendered)."), True),
    ui.input_action_button("share", "Copy link to this policy", class_="btn-sm btn-outline-secondary w-100"),
    ui.div(id="share_out", class_="share-out"),
    width=330, open="desktop",
)

score_page = ui.layout_sidebar(
    sidebar,
    ui.div(ui.span("Try a profile:", class_="note"),
           *[ui.input_action_button(f"preset_{k}", lab) for k, lab in PRESETS.items()], class_="presets"),
    ui.card(ui.output_ui("summary")),
    ui.layout_columns(
        ui.card(ui.card_header("What each model predicts"), ui.output_ui("scores")),
        ui.card(ui.card_header(info("Why? What drives the risk", "From the penalised MLR, whose effects "
                               "add up exactly. Each bar compares this policy with a typical funeral policy.")),
                ui.input_radio_buttons("target", None, {"CAN_LAP": "Lapse risk", "SUR": "Surrender risk"},
                                       inline=True),
                ui.output_ui("drivers")),
        col_widths={"sm": 12, "lg": [6, 6]},
    ),
    ui.layout_columns(
        ui.card(ui.card_header("What if one input changed?"),
                ui.input_select("whatif_var", None, {"PREMIUM": "Vary the premium", "INCOME": "Vary the income",
                                                     "TERM": "Vary the term",
                                                     "PS_LAPSE1": "Vary the broker lapse history"}),
                ui.output_ui("whatif")),
        ui.card(ui.card_header("Where this policy sits"), ui.output_ui("context")),
        col_widths={"sm": 12, "lg": [8, 4]},
    ),
)

NUM_EXPLORE = {"PREMIUM": "Monthly premium", "INCOME": "Monthly income", "TERM": "Policy term (years)",
               "PS_LAPSE1": "Broker lapse history (%)", "PAYER_AGE_AT_COMMENCEMENT": "Payer age at commencement"}
CAT_EXPLORE = {"PRODUCT_GROUP": "Product group", "PAYMENT_MODE": "Payment mode",
               "PAYER_AGE_GROUP": "Payer age group", "INCOME_GROUP": "Income group",
               "PAYER_GENDER": "Payer gender", "PAYER_MARITAL_STATUS": "Payer marital status"}

explore_page = ui.layout_sidebar(
    ui.sidebar(
        ui.input_radio_buttons("explore_kind", "View", {"cat": "Status mix by group",
                                                        "num": "Distribution of a number"}),
        ui.panel_conditional("input.explore_kind === 'cat'",
                             ui.input_select("cat_var", "Group policies by", CAT_EXPLORE)),
        ui.panel_conditional("input.explore_kind === 'num'",
                             ui.input_select("num_var", "Variable", NUM_EXPLORE),
                             ui.input_slider("bin_width", "Smoothing (bin width)", 1, 10, 2)),
        ui.p("Counts come from the cleaned modelling data (289,907 policies). Hover over a bar or line "
             "for exact values.", class_="note"),
        width=300, open="desktop",
    ),
    ui.card(ui.output_ui("explore")),
)

about_page = ui.div(
    ui.card(
        ui.card_header("How to read this app"),
        ui.markdown(f"""
**Three models, one test.** All three were trained on the same 70% of policies (balanced with SMOTE-NC)
and scored on the same 30% held-out test set. On that test set the histogram gradient boosting model is
the most accurate ({CONST['metrics']['hgb']['accuracy']:.0%}; macro-F1 {CONST['metrics']['hgb']['macro_f1']:.2f}).
The penalised MLR and FDA-MARS catch more surrenders but raise many false alarms.

**Real-world probabilities.** Training on balanced classes makes each model treat the three statuses as
equally common. With *Real-world probabilities* on, the app re-weights each model's output to the portfolio's
real mix (66% active, 30% cancelled or lapsed, 4% surrendered), so a typical policy gets a typical risk.

**Why? panel.** This panel uses the penalised MLR, because its effects add up exactly. Each bar shows how
much one input moves the odds of lapse (or surrender) against staying active, compared with a typical funeral
policy (the most common combination in the data: RSO stop order through Paypoint 224, R{BASELINE['PREMIUM']:,.0f} premium, R{BASELINE['INCOME']:,.0f} income, {BASELINE['TERM']:.0f}-year term, payer aged {BASELINE['PAYER_AGE_GROUP']}).

**Suggested action.** The action bands are illustrative, not a business rule. They use the average real-world
risk across the three models: under 25% lapse risk means no action, 25–45% a check-in call, and over 45% a
retention offer. A surrender risk of 15% or more (the top 10% of policies) adds a surrender conversation.

**Sharing.** *Copy link to this policy* puts the current inputs in the page address, so the link opens
the app with the same policy filled in.

**Privacy.** No individual policy data ships with this app: only aggregated counts and fitted model
parameters. It runs entirely in your browser via Shinylive.
"""),
    ),
    class_="container", style="max-width:820px;padding-top:1rem",
)

app_ui = ui.page_navbar(
    ui.nav_panel("Score a policy", score_page),
    ui.nav_panel("Explore the data", explore_page),
    ui.nav_panel("About", about_page),
    title="Policy retention scoring",
    header=ui.TagList(ui.tags.style(CSS), ui.tags.script(JS)),
    fillable=False,
    lang="en",
)


# ----------------------------------------------------------------------------- server
def server(input, output, session):
    fitted = {}

    def get_models():
        if not fitted:
            fitted["mlr"] = models.PenalisedMultinomial()
            fitted["fda"] = models.FdaMars()
            fitted["hgb"] = models.HistGradientBoosting()
        return fitted

    def apply_values(vals):
        for k, v in vals.items():
            if k in models.NUMERIC:
                try:
                    v = float(v)
                except (TypeError, ValueError):
                    continue
                if k == "PS_LAPSE1":
                    ui.update_slider(k, value=min(max(v, 50), 100))
                else:
                    ui.update_numeric(k, value=v)
            elif k in models.FACTORS and v in LEVELS[k]:
                ui.update_select(k, selected=v)

    def preset_handler(key):
        @reactive.effect
        @reactive.event(input[f"preset_{key}"])
        def _():
            apply_values({k: v for k, v in CONST["presets"][key].items() if k != "n"})

    for key in PRESETS:
        preset_handler(key)

    @reactive.effect
    @reactive.event(input.url_params)
    def _from_url():
        q = parse_qs((input.url_params() or "").lstrip("?"))
        vals = {k: v[0] for k, v in q.items() if k in models.FEATURES}
        if vals:
            apply_values(vals)

    @reactive.effect
    @reactive.event(input.share)
    async def _share():
        row = policy()
        if row is None:
            return
        q = urlencode({k: (row[k].iloc[0] if k in models.FACTORS else f"{row[k].iloc[0]:g}")
                       for k in models.FEATURES})
        await session.send_custom_message("share_link", {"query": q})

    @reactive.calc
    def policy():
        row = {}
        for v in models.NUMERIC:
            val = input[v]()
            if val is None:
                return None
            row[v] = float(val)
        for v in models.FACTORS:
            row[v] = input[v]()
        return pd.DataFrame([row])

    @reactive.calc
    def raw_probs():
        df = policy()
        if df is None:
            return None
        return {k: m.predict_proba(df)[0] for k, m in get_models().items()}

    @reactive.calc
    def shown_probs():
        p = raw_probs()
        if p is None:
            return None
        return {k: realworld(v) if input.realworld() else v for k, v in p.items()}

    @render.ui
    def summary():
        raw = raw_probs()
        if raw is None:
            return ui.p("Enter a value for every number on the left.", class_="note")
        rw = {k: realworld(v) for k, v in raw.items()}
        tops = {k: CLASSES[int(np.argmax(v))] for k, v in shown_probs().items()}
        if len(set(tops.values())) == 1:
            head = ui.p("All three models agree: most likely ",
                        ui.tags.b(LABELS[next(iter(tops.values()))].lower()), ".", class_="headline")
        else:
            parts = [f"{MODEL_SHORT[k]}: {LABELS[c].lower()}" for k, c in tops.items()]
            head = ui.p("The models disagree. ", ui.span(" · ".join(parts), style="font-size:1rem"),
                        class_="headline")
        lapse = float(np.mean([v[CLASSES.index("CAN_LAP")] for v in rw.values()]))
        sur = float(np.mean([v[CLASSES.index("SUR")] for v in rw.values()]))
        if lapse >= 0.45:
            level, dots, act = ("High lapse risk", "●●●",
                                "Suggested action: retention offer. Contact the client with a tailored offer.")
        elif lapse >= 0.25:
            level, dots, act = ("Moderate lapse risk", "●●○",
                                "Suggested action: check-in call. Confirm the policy still fits and payments are on track.")
        else:
            level, dots, act = "Low lapse risk", "●○○", "Suggested action: none beyond normal servicing."
        extra = []
        if sur >= 0.15:
            extra.append(ui.div("Surrender risk is high: talk through alternatives such as a premium holiday "
                                "or reduced cover.", style="margin-top:.2rem"))
        return ui.TagList(
            head,
            ui.div(
                ui.div(ui.span(dots, class_="dots"), " ", ui.span(level, class_="action-level")),
                ui.div(ui.div(act), *extra,
                       ui.div(f"Average real-world risk across the three models: {lapse:.0%} lapse and "
                              f"{sur:.0%} surrender (portfolio averages: 30% and 4%). Illustrative thresholds.",
                              class_="note", style="margin-top:.2rem")),
                class_="action"),
        )

    @render.ui
    def scores():
        probs = shown_probs()
        if probs is None:
            return ui.p("Enter a value for every number on the left.", class_="note")
        blocks = []
        for key in ("mlr", "fda", "hgb"):
            p = probs[key]
            rows = []
            for c in SHOW_ORDER:
                v = 100 * p[CLASSES.index(c)]
                rows.append(ui.div(
                    ui.span(ui.span(class_="swatch", style=f"background:{COLORS[c]}"), LABELS[c]),
                    ui.div(ui.div(class_="prob-fill", style=f"width:{v:.1f}%;background:{COLORS[c]}"),
                           class_="prob-track", title=f"{MODEL_SHORT[key]} · {LABELS[c]}: {v:.1f}%"),
                    ui.span(f"{v:.0f}%", class_="prob-val"), class_="prob-row"))
            blocks.append(ui.div(
                ui.div(ui.tags.h6(MODEL_NAMES[key]), ui.span(SCORES_NOTE[key], class_="model-meta"),
                       class_="model-title"),
                *rows, class_="model-block"))
        mode = "the real-world class mix" if input.realworld() else "balanced classes (raw model output)"
        return ui.TagList(*blocks, ui.p(f"Probabilities for {mode}.", class_="note"))

    @render.ui
    def drivers():
        df = policy()
        if df is None:
            return None
        target = input.target()
        contrib = get_models()["mlr"].contributions(df, pd.DataFrame([BASELINE]), target)
        items = sorted(((k, v) for k, v in contrib.items() if abs(v) > 0.02), key=lambda kv: -abs(kv[1]))[:6]
        word = "lapse" if target == "CAN_LAP" else "surrender"
        if not items:
            return ui.p("This policy matches the typical funeral policy, so no input moves the risk. "
                        "Change an input or try another profile.", class_="note")
        lim = max(1.0, max(abs(v) for _, v in items))
        rows = []
        for var, v in items:
            cur, base = df[var].iloc[0], BASELINE[var]
            if var in models.NUMERIC:
                desc = f"{VAR_LABELS[var]} {fmt_num(var, cur)} (vs {fmt_num(var, base)})"
            else:
                desc = f"{VAR_LABELS[var]}: {short_level(var, cur)} (vs {short_level(var, base)})"
            w = 50 * abs(v) / lim
            left = 50 if v > 0 else 50 - w
            color = COLORS[target] if v > 0 else COLORS["ACT"]
            mult = float(np.exp(abs(v)))
            val = f"×{mult:.1f}" if v > 0 else f"÷{mult:.1f}"
            tip = (f"{desc}: {'raises' if v > 0 else 'lowers'} the odds of {word} against staying active "
                   f"by a factor of {mult:.2f}")
            rows.append(ui.div(ui.span(desc),
                               ui.div(ui.div(class_="contrib-bar",
                                             style=f"left:{left:.1f}%;width:{w:.1f}%;background:{color}"),
                                      class_="contrib-track", title=tip),
                               ui.span(val, class_="contrib-val", title=tip), class_="contrib"))
        return ui.TagList(
            ui.div(ui.div(), ui.div(ui.span("← towards active"), ui.span(f"towards {word} →")), ui.div("odds"),
                   class_="contrib-axis"),
            *rows,
            ui.p("Compared with a typical funeral policy. Odds multipliers come from the penalised MLR.",
                 class_="note", style="margin-top:.5rem"))

    @render.ui
    def whatif():
        df = policy()
        if df is None:
            return None
        var, target = input.whatif_var(), input.target()
        cur = float(df[var].iloc[0])
        lo, hi = RANGES[var]
        lo, hi = min(lo, cur), max(hi, cur)
        grid = np.linspace(lo, hi, 41)
        if var == "TERM":
            grid = np.unique(np.round(grid))
        frame = pd.concat([df] * len(grid), ignore_index=True)
        frame[var] = grid
        series = []
        for key, m in get_models().items():
            p = m.predict_proba(frame)
            if input.realworld():
                p = realworld(p)
            series.append({"name": MODEL_SHORT[key], "color": MODEL_COLORS[key], "x": grid,
                           "y": p[:, CLASSES.index(target)]})
        word = "lapse" if target == "CAN_LAP" else "surrender"
        pre, post = NUM_UNITS[var]
        chart = sc.line_chart(series, VAR_LABELS[var], f"Probability of {word}", y_max=1.0,
                              marker_x=cur, marker_label="this policy",
                              x_fmt=lambda v: f"{pre}{sc._fmt_num(v)}{post}")
        return ui.TagList(
            sc.legend([(MODEL_SHORT[k], MODEL_COLORS[k]) for k in MODEL_SHORT]),
            chart,
            ui.p("Everything else stays as entered. The lapse/surrender choice in the 'Why?' panel also "
                 "sets this chart. HGB moves in steps because it is built from trees.", class_="note"))

    @render.ui
    def context():
        df = policy()
        if df is None:
            return None
        rows = []
        for var, lab in [("PREMIUM", "Premium"), ("INCOME", "Income"), ("TERM", "Term")]:
            v = float(df[var].iloc[0])
            p = min(max(percentile(var, v), 0), 100)
            rows.append(ui.div(
                ui.div(ui.tags.b(f"{lab} {fmt_num(var, v)}"), f" is higher than {p:.0f}% of policies"),
                ui.div(ui.div(class_="pct-mark", style=f"left:calc({p:.1f}% - 1.5px)"), class_="pct-track",
                       title=f"{p:.0f}th percentile"),
                class_="pct-row"))
        prod = df["PRODUCT_GROUP"].iloc[0]
        sub = CATS[(CATS.variable == "PRODUCT_GROUP") & (CATS.level == prod)]
        if len(sub):
            lapse = float(sub[sub.STATUS == "CAN_LAP"].pct.sum())
            rows.append(ui.p(f"Of all {choices('PRODUCT_GROUP')[prod].lower()} policies in the data, "
                             f"{lapse:.0f}% were cancelled or lapsed.", class_="note"))
        return ui.TagList(*rows)

    @render.ui
    def explore():
        if input.explore_kind() == "num":
            var = input.num_var()
            d = BINS[BINS.variable == var].copy()
            w = input.bin_width()
            d["grp"] = (d["bin"] - 1) // w
            g = d.groupby(["grp", "STATUS"], as_index=False).agg(lo=("lo", "min"), hi=("hi", "max"),
                                                                  n=("n", "sum"))
            series = []
            for c in SHOW_ORDER:
                s = g[g.STATUS == c].sort_values("lo")
                series.append({"name": LABELS[c], "color": COLORS[c], "x": ((s.lo + s.hi) / 2).to_numpy(),
                               "y": (s.n / s.n.sum()).to_numpy()})
            return ui.TagList(
                ui.h5(f"{NUM_EXPLORE[var]}: share of each status's policies"),
                sc.legend([(LABELS[c], COLORS[c]) for c in SHOW_ORDER]),
                sc.line_chart(series, NUM_EXPLORE[var], "% of status", width=760, height=360),
                ui.p("Each line sums to 100%, so the shapes can be compared even though active policies "
                     "far outnumber the others.", class_="note"))
        var = input.cat_var()
        d = CATS[CATS.variable == var]
        if var == "INCOME_GROUP":
            order = ["<1k", "1k-5k", "5k-10k", "10k-20k", "20k-50k", "50k+"]
        elif var == "PAYER_AGE_GROUP":
            order = sorted(d.level.unique())
        else:
            order = d.groupby("level")["group_n"].first().sort_values(ascending=False).index.tolist()
        rows = []
        for lv in order:
            s = d[d.level == lv]
            if not len(s):
                continue
            label = lv if var in ("INCOME_GROUP", "PAYER_AGE_GROUP") else choices_any(var, lv)
            rows.append((label, int(s.group_n.iloc[0]), {r.STATUS: r.pct for r in s.itertuples()}))
        return ui.TagList(
            ui.h5(f"Policy status by {CAT_EXPLORE[var].lower()}"),
            sc.legend([(LABELS[c], COLORS[c]) for c in SHOW_ORDER]),
            sc.stacked_rows(rows, COLORS, LABELS, SHOW_ORDER),
            ui.p("Small groups (low n) can look extreme; check the count on the right.", class_="note"))


app = App(app_ui, server)
