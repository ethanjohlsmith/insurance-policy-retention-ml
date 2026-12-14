"""Tiny dependency-free SVG/HTML charts for the app (no matplotlib download).

Every mark carries a <title> so the browser shows a tooltip on hover.
"""
from html import escape

import numpy as np
from shiny import ui

INK, INK2, GRID, AXIS = "#191919", "#666666", "#ececec", "#cfcfcf"


def _nice_ticks(lo, hi, n=5):
    span = hi - lo
    if span <= 0:
        return [lo]
    raw = span / n
    mag = 10 ** np.floor(np.log10(raw))
    step = min((s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= raw), default=raw)
    start = np.ceil(lo / step) * step
    return list(np.arange(start, hi + step * 1e-9, step))


def _fmt_num(v):
    if abs(v) >= 1000:
        return f"{v / 1000:g}k"
    return f"{v:g}"


def line_chart(series, x_label, y_label, *, y_max=None, marker_x=None, marker_label=None,
               x_fmt=_fmt_num, y_pct=True, width=640, height=300, step=False):
    """series: list of dicts {name, color, x (array), y (array)}."""
    ml, mr, mt, mb = 52, 16, 14, 44
    pw, ph = width - ml - mr, height - mt - mb
    xs = np.concatenate([np.asarray(s["x"], float) for s in series])
    x0, x1 = float(xs.min()), float(xs.max())
    if marker_x is not None:
        x0, x1 = min(x0, marker_x), max(x1, marker_x)
    ymax = y_max or max(float(np.max(s["y"])) for s in series) * 1.08 or 1
    sx = lambda v: ml + (v - x0) / (x1 - x0 or 1) * pw  # noqa: E731
    sy = lambda v: mt + ph - v / ymax * ph  # noqa: E731
    yfmt = (lambda v: f"{100 * v:.0f}%") if y_pct else (lambda v: f"{v:g}")
    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" '
             f'style="font-family:inherit;font-size:11px;max-width:{width}px;display:block">']
    for t in _nice_ticks(0, ymax, 4):
        y = sy(t)
        parts.append(f'<line x1="{ml}" x2="{ml + pw}" y1="{y:.1f}" y2="{y:.1f}" stroke="{GRID}"/>')
        parts.append(f'<text x="{ml - 6}" y="{y + 3.5:.1f}" text-anchor="end" fill="{INK2}">{yfmt(t)}</text>')
    for t in _nice_ticks(x0, x1, 5):
        x = sx(t)
        parts.append(f'<text x="{x:.1f}" y="{mt + ph + 16}" text-anchor="middle" fill="{INK2}">{x_fmt(t)}</text>')
    parts.append(f'<line x1="{ml}" x2="{ml + pw}" y1="{mt + ph}" y2="{mt + ph}" stroke="{AXIS}"/>')
    parts.append(f'<text x="{ml + pw / 2}" y="{height - 6}" text-anchor="middle" fill="{INK2}">{escape(x_label)}</text>')
    parts.append(f'<text transform="translate(12,{mt + ph / 2}) rotate(-90)" text-anchor="middle" '
                 f'fill="{INK2}">{escape(y_label)}</text>')
    if marker_x is not None:
        x = sx(marker_x)
        parts.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{mt}" y2="{mt + ph}" stroke="{INK}" '
                     f'stroke-width="1.2" stroke-dasharray="4 3"/>')
        if marker_label:
            anchor = "end" if x > ml + pw * 0.8 else "start"
            dx = -5 if anchor == "end" else 5
            parts.append(f'<text x="{x + dx:.1f}" y="{mt + 10}" text-anchor="{anchor}" fill="{INK}">'
                         f'{escape(marker_label)}</text>')
    for s in series:
        x, y = np.asarray(s["x"], float), np.asarray(s["y"], float)
        if step:
            xx = np.repeat(x, 2)[1:]
            yy = np.repeat(y, 2)[:-1]
            pts = " ".join(f"{sx(a):.1f},{sy(b):.1f}" for a, b in zip(xx, yy))
        else:
            pts = " ".join(f"{sx(a):.1f},{sy(b):.1f}" for a, b in zip(x, y))
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{s["color"]}" stroke-width="2" '
                     f'stroke-linejoin="round" stroke-linecap="round"/>')
    # hover targets (bigger than the marks)
    for s in series:
        x, y = np.asarray(s["x"], float), np.asarray(s["y"], float)
        for a, b in zip(x, y):
            parts.append(f'<circle cx="{sx(a):.1f}" cy="{sy(b):.1f}" r="6" fill="transparent">'
                         f'<title>{escape(s["name"])} · {escape(x_label)} {x_fmt(a)}: {yfmt(b)}</title></circle>')
    parts.append("</svg>")
    return ui.HTML("".join(parts))


def legend(items):
    return ui.div(*[ui.span(ui.span(class_="swatch", style=f"background:{c}"), name, class_="lg")
                    for name, c in items], class_="html-legend")


def stacked_rows(rows, colors, labels, order):
    """rows: list of (label, n_total, {class: pct}). HTML 100% stacked bars."""
    out = []
    for lab, n, pcts in rows:
        segs = []
        for k in order:
            p = pcts.get(k, 0.0)
            txt = f"{p:.0f}%" if p >= 9 else ""
            segs.append(ui.div(txt, class_="seg", style=f"width:{p:.2f}%;background:{colors[k]}",
                               title=f"{lab} · {labels[k]}: {p:.1f}% of {n:,} policies"))
        out.append(ui.div(ui.div(lab, class_="row-lab"), ui.div(*segs, class_="stack"),
                          ui.div(f"n={n:,}", class_="row-n"), class_="stack-row"))
    return ui.div(*out, class_="stack-chart")
