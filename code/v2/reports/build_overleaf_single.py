r"""Build one self-contained .tex for Overleaf (IEEE journal template) from reports/wk9/wk9_src.tex.

The single file has no \input: numbers are written in, table rows are pasted in, the two diagrams are
inline TikZ, the four data figures are drawn with pgfplots from the result files, and the reference
list is the thebibliography block that BibTeX wrote (wk9_src.bbl). Overleaf only needs IEEEtran.cls,
which its IEEE template already has.

usage (from the project folder, after compiling reports/wk9/wk9_src.tex once so the .bbl exists):
    python code/v2/reports/build_overleaf_single.py
reads:
    reports/wk9/wk9_src.tex, wk9_src.bbl, fig_pipeline.tex, fig_hgstgn.tex, generated/numbers.tex,
    generated/tab_*_rows.tex, results/v2/metrics.json, results/v2/eda/monthly_rate_by_region.csv,
    reports/generated/figs/fig_pr_curves.pdf and fig_reliability.pdf (curve points read from the
    vector paths of the Delta figures, since the predictions stay on Delta)
writes:
    reports/wk9/main.tex
"""
from __future__ import annotations

import csv
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
W9 = os.path.join(ROOT, "reports", "wk9")
RES = os.path.join(ROOT, "results", "v2")
FIGS = os.path.join(ROOT, "reports", "generated", "figs")

COLORS = r"""\definecolor{cLGBM}{HTML}{1B9E77}
\definecolor{cHG}{HTML}{D95F02}
\definecolor{cTabM}{HTML}{7570B3}
\definecolor{cEns}{HTML}{E7298A}
\definecolor{cRF}{HTML}{66A61E}
\definecolor{cClim}{HTML}{A6761D}
\definecolor{cPers}{HTML}{999999}"""


def fmt(v: float, nd: int = 4) -> str:
    return f"{v:.{nd}f}".rstrip("0").rstrip(".") if "." in f"{v:.{nd}f}" else f"{v:.{nd}f}"


# ---------------------------------------------------------------- figures
def fig_monthly() -> str:
    rows = list(csv.DictReader(open(os.path.join(RES, "eda", "monthly_rate_by_region.csv"))))
    regs = [("South", "cTabM"), ("Northeast", "cHG"), ("Midwest", "cLGBM"), ("West", "cEns")]
    ymax = max(100 * float(r["rate"]) for r in rows) * 1.05
    out = [r"\begin{tikzpicture}",
           r"\begin{groupplot}[group style={group size=2 by 2, horizontal sep=0.25cm, vertical sep=0.3cm,"
           r" xticklabels at=edge bottom, yticklabels at=edge left},",
           r" scale only axis, width=3.35cm, height=1.85cm, xmin=2017, xmax=2026, ymin=0, ymax=" + f"{ymax:.2f},",
           r" xtick={2017,2019,2021,2023,2025}, xticklabels={2017,2019,2021,2023,2025}, ytick={0,2,4,6},",
           r" tick label style={font=\scriptsize}, tick align=outside, axis line style={black!60}]"]
    for k, (reg, col) in enumerate(regs):
        opts = []
        if k % 2 == 0:
            opts.append(r"ylabel={\scriptsize Rate (\%)}")
        out.append(r"\nextgroupplot[" + ", ".join(opts) + "]")
        out.append(r"\fill[black!7] (axis cs:2022,0) rectangle (axis cs:2024," + f"{ymax:.2f});")
        out.append(r"\fill[black!15] (axis cs:2024,0) rectangle (axis cs:2026," + f"{ymax:.2f});")
        pts = []
        for r in rows:
            if r["region"] != reg:
                continue
            y, m = int(r["month"][:4]), int(r["month"][5:7])
            pts.append(f"({y + (m - 0.5) / 12:.3f},{100 * float(r['rate']):.2f})")
        out.append(r"\addplot[" + col + r", line width=0.6pt] coordinates {" + " ".join(pts) + "};")
        out.append(r"\node[anchor=north west, font=\scriptsize\bfseries, text=" + col + r"] at (rel axis cs:0.02,0.98) {"
                   + reg + "};")
        if k < 2:
            out.append(r"\node[anchor=south, font=\tiny] at (axis cs:2023,6.25) {val};")
            out.append(r"\node[anchor=south, font=\tiny] at (axis cs:2025,6.25) {test};")
    out += [r"\end{groupplot}", r"\end{tikzpicture}"]
    return "\n".join(out)


def fig_hazard(m: dict) -> str:
    fams = [("none", "no\\\\product"), ("wind", "wind"), ("winter_ice", "winter\\\\and ice"), ("tropical", "tropical"),
            ("flood", "flood"), ("heat", "heat"), ("cold", "cold"), ("fire", "fire\\\\weather"),
            ("convective", "convect.\\\\watch")]
    bh = m["by_hazard"]
    fams = [f for f in fams if f[0] in bh]
    labels = ",".join("{" + lab + "\\\\" + f"{int(bh[k]['n_days_pos']):,}".replace(",", "{,}") + "}" for k, lab in fams)
    out = [r"\begin{tikzpicture}",
           r"\begin{axis}[ybar, bar width=4.2pt, scale only axis, width=7.3cm, height=3.4cm, ymin=0, ymax=1,",
           r" ylabel={\scriptsize Test PR-AUC}, symbolic x coords={" + ",".join(k for k, _ in fams) + "},",
           r" xtick=data, xticklabels={" + labels + "},",
           r" xticklabel style={align=center, font=\tiny}, yticklabel style={font=\scriptsize},",
           r" enlarge x limits=0.07, tick align=outside, axis line style={black!60},",
           r" legend style={at={(0.02,0.98)}, anchor=north west, draw=none, font=\scriptsize},",
           r" legend cell align=left, legend image code/.code={\draw[#1, draw=none] (0cm,-0.08cm) rectangle (0.25cm,0.1cm);}]"]
    for key, col, lab in (("lgbm", "cLGBM", "LightGBM"), ("hgstgn", "cHG", "HG-STGN")):
        pts = []
        for k, _ in fams:
            v, lo, hi = bh[k][key], bh[k][key + "_lo"], bh[k][key + "_hi"]
            pts.append(f"({k},{v:.3f}) += (0,{hi - v:.3f}) -= (0,{v - lo:.3f})")
        out.append(r"\addplot[fill=" + col + r", draw=none, error bars/.cd, y dir=both, y explicit,"
                   r" error bar style={black, line width=0.4pt}, error mark options={rotate=90, mark size=1pt, black}]"
                   " coordinates {" + " ".join(pts) + "};")
        out.append(r"\addlegendentry{" + lab + "}")
    out += [r"\end{axis}", r"\end{tikzpicture}"]
    return "\n".join(out)


def _curves(pdf: str):
    import pdfplumber
    p = pdfplumber.open(os.path.join(FIGS, pdf)).pages[0]
    return p.curves


def _thin(pts, mind=1.2):
    keep = [pts[0]]
    for x, y in pts[1:]:
        if abs(x - keep[-1][0]) + abs(y - keep[-1][1]) >= mind:
            keep.append((x, y))
    if keep[-1] != pts[-1]:
        keep.append(pts[-1])
    return keep


def fig_pr(m: dict) -> str:
    # axis frame of the Delta figure, from its tick marks: recall 0 at x=40.60, 1 at x=236.88;
    # precision 0 at top=165.56, 1 at top=11.68 (points)
    X0, X1, Y0, Y1 = 40.60, 236.88, 165.56, 11.68
    by_color = {}
    for c in _curves("fig_pr_curves.pdf"):
        col = c.get("stroking_color")
        if c.get("linewidth", 0) < 1 or len(c["pts"]) < 50:
            continue
        key = tuple(round(v, 3) for v in col) if isinstance(col, (list, tuple)) else (round(col, 3),)
        by_color[key] = c["pts"]
    spec = [((0.6,), "cPers", "Persistence", m["models"]["persistence"]["pr_auc"]),
            ((0.651, 0.463, 0.114), "cClim", "Climatology", m["models"]["climatology"]["pr_auc"]),
            ((0.4, 0.651, 0.118), "cRF", "Random forest", m["models"]["rf"]["pr_auc"]),
            ((0.106, 0.62, 0.467), "cLGBM", "LightGBM", m["models"]["lgbm"]["pr_auc"]),
            ((0.459, 0.439, 0.702), "cTabM", "TabM", m["models"]["tabm"]["pr_auc"]),
            ((0.851, 0.373, 0.008), "cHG", "HG-STGN", None),
            ((0.906, 0.161, 0.541), "cEns", "Ensemble", m["models"]["ensemble"]["pr_auc"])]
    hg_seed = json.load(open(os.path.join(RES, "models", "hgstgn.json")))["seed_mean_prob_pr_auc"]
    # the climatology curve has only 92 points, so it is taken from all curves with that color
    for c in _curves("fig_pr_curves.pdf"):
        col = c.get("stroking_color")
        if isinstance(col, (list, tuple)) and tuple(round(v, 3) for v in col) == (0.651, 0.463, 0.114) and len(c["pts"]) > 10:
            by_color[(0.651, 0.463, 0.114)] = c["pts"]
    out = [r"\begin{tikzpicture}",
           r"\begin{axis}[scale only axis, width=6.3cm, height=4.1cm, xmin=0, xmax=1, ymin=0, ymax=1,",
           r" xlabel={\scriptsize Recall}, ylabel={\scriptsize Precision}, tick label style={font=\scriptsize},",
           r" tick align=outside, axis line style={black!60},",
           r" legend style={at={(0.98,0.98)}, anchor=north east, draw=none, fill=white, fill opacity=0.85,"
           r" text opacity=1, font=\scriptsize}, legend cell align=left]"]
    for key, col, lab, ap in spec:
        pts = by_color.get(key)
        if pts is None:
            raise SystemExit(f"curve {lab} not found in fig_pr_curves.pdf")
        xy = [((x - X0) / (X1 - X0), (Y0 - y) / (Y0 - Y1)) for x, y in pts]
        xy = _thin(xy, 0.006)
        ap = hg_seed if ap is None else ap
        out.append(r"\addplot[" + col + r", line width=0.7pt, mark=none] coordinates {"
                   + " ".join(f"({x:.4f},{y:.4f})" for x, y in xy) + "};")
        out.append(r"\addlegendentry{" + f"{lab} ({ap:.3f})" + "}")
    br = m["data"]["test"]["rate"]
    out.append(r"\addplot[black, dashed, line width=0.6pt] coordinates {(0," + f"{br:.4f}) (1,{br:.4f})" + "};")
    out.append(r"\addlegendentry{" + f"Base rate ({br:.3f})" + "}")
    out += [r"\end{axis}", r"\end{tikzpicture}"]
    return "\n".join(out)


def fig_reliability(m: dict) -> str:
    # log axes of the Delta figure, from its tick marks: x 1e-3 at 76.87, 1e0 at 234.46;
    # y 1e-3 at top=138.61, 1e0 at top=15.69
    import math
    X0, X1, Y0, Y1 = 76.87, 234.46, 138.61, 15.69
    series = {}
    for c in _curves("fig_reliability.pdf"):
        col = c.get("stroking_color")
        if isinstance(col, (list, tuple)) and len(c["pts"]) == 10 and c.get("linewidth", 0) >= 1:
            key = tuple(round(v, 3) for v in col)
            span = max(x for x, _ in c["pts"]) - min(x for x, _ in c["pts"])
            if span > 20 and (key not in series or span > series[key][0]):     # the data line, not a legend marker
                series[key] = (span, c["pts"])
    series = {k: v[1] for k, v in series.items()}
    to = lambda x, y: (10 ** (-3 + 3 * (x - X0) / (X1 - X0)), 10 ** (-3 + 3 * (Y0 - y) / (Y0 - Y1)))
    out = [r"\begin{tikzpicture}",
           r"\begin{loglogaxis}[scale only axis, width=5.2cm, height=3.6cm, xmin=2e-4, xmax=1, ymin=2e-4, ymax=1,",
           r" xlabel={\scriptsize Mean predicted probability (decile bins)}, ylabel={\scriptsize Observed rate},",
           r" tick label style={font=\scriptsize}, tick align=outside, axis line style={black!60},",
           r" legend style={at={(0.02,0.98)}, anchor=north west, draw=none, font=\tiny}, legend cell align=left]",
           r"\addplot[black!60, dashed, line width=0.5pt, forget plot] coordinates {(2e-4,2e-4) (1,1)};"]
    hg_brier_seedavg = None
    for key, col, lab, brier in (((0.106, 0.62, 0.467), "cLGBM", "LightGBM", m["models"]["lgbm"]["brier"]),
                                 ((0.851, 0.373, 0.008), "cHG", "HG-STGN", hg_brier_seedavg)):
        pts = series.get(key)
        if pts is None:
            raise SystemExit(f"series {lab} not found in fig_reliability.pdf")
        xy = [to(x, y) for x, y in pts]
        out.append(r"\addplot[" + col + r", line width=0.7pt, mark=*, mark size=1.1pt] coordinates {"
                   + " ".join(f"({x:.3e},{y:.3e})" for x, y in xy) + "};")
        out.append(r"\addlegendentry{" + lab + "}")
    out += [r"\end{loglogaxis}", r"\end{tikzpicture}"]
    return "\n".join(out)


# ---------------------------------------------------------------- main
def main() -> None:
    m = json.load(open(os.path.join(RES, "metrics.json")))
    s = open(os.path.join(W9, "wk9_src.tex")).read()

    # preamble: drop the macro machinery, add pgfplots and colors
    s = s.replace("\\usepackage{xspace}\n\\xspaceaddexceptions{]}\n", "")
    s = s.replace("\\input{generated/numbers.tex}\n", "")
    s = re.sub(r"\\newcommand\{\\pw\}.*\n", "", s)
    s = re.sub(r"\\newcommand\{\\resultfig\}\[2\]\{%\n(.*\n){4}", "", s)
    s = re.sub(r"\\makeatletter\\newcommand\{\\inputrows\}.*\n", "", s)
    s = re.sub(r"\\newcommand\{\\HG\}.*\n", "", s)
    s = s.replace("\\usetikzlibrary{arrows.meta,positioning}\n",
                  "\\usetikzlibrary{arrows.meta,positioning}\n\\usepackage{pgfplots}\n\\pgfplotsset{compat=1.17}\n"
                  "\\usepgfplotslibrary{groupplots}\n" + COLORS + "\n")

    figs = {"fig_monthly_rate": fig_monthly(), "fig_by_hazard": fig_hazard(m), "fig_pr_curves": fig_pr(m),
            "fig_reliability": fig_reliability(m)}
    s = re.sub(r"\\resultfig\{(\w+)\}\{[^}]*\}", lambda mm: figs[mm.group(1)], s)

    def rows(mm):
        return open(os.path.join(W9, mm.group(1))).read().strip()
    s = re.sub(r"\\inputrows\{([^}]+)\}", rows, s)

    def tikz(mm):
        lines = [ln for ln in open(os.path.join(W9, mm.group(1))).read().splitlines() if not ln.lstrip().startswith("%")]
        txt = "\n".join(lines)
        # the diagram sits inside \resizebox{...}{...}, where a # in a style would be doubled, so the box
        # color is given as a plain fill key instead of a style parameter
        txt = txt.replace(", fill=#1},", "},").replace("  box/.default=white,\n", "")
        txt = re.sub(r"\[box=([^,\]]+)", r"[box, fill=\1", txt)
        if "#" in txt:
            raise SystemExit("a # is left in an inlined diagram")
        return txt
    s = re.sub(r"\\input\{(fig_\w+\.tex)\}", tikz, s)

    s = s.replace("\\pw\n", "\\noindent\\textit{Primary writer: Neel Modi}\\par\\smallskip\n")

    # numbers
    macros = {}
    for ln in open(os.path.join(W9, "generated", "numbers.tex")):
        mm = re.match(r"\\newcommand\{\\(\w+)\}\{(.*)\\xspace\}", ln)
        if mm:
            macros[mm.group(1)] = mm.group(2)
    macros["HG"] = "HG-STGN"
    for name in sorted(macros, key=len, reverse=True):
        s = re.sub(r"\\" + name + r"(?![A-Za-z])", lambda _m, v=macros[name]: v, s)
    left = sorted(set(re.findall(r"\\N[A-Z][A-Za-z]+", s)))
    if left:
        raise SystemExit(f"unexpanded macros: {left}")

    # bibliography
    bbl = open(os.path.join(W9, "wk9_src.bbl")).read()
    bbl = "\n".join(ln for ln in bbl.splitlines() if not ln.startswith("% Generated by"))
    s = re.sub(r"\\bibliographystyle\{[^}]*\}\n\\bibliography\{[^}]*\}", lambda _m: bbl, s)

    # comments: keep the section separators, drop the rest of the full-line comments after the first line
    out, first = [], True
    for ln in s.splitlines():
        if ln.lstrip().startswith("%") and not first and not ln.startswith("%====="):
            continue
        first = False
        out.append(ln)
    s = "\n".join(out) + "\n"
    s = re.sub(r"\n{3,}", "\n\n", s)
    open(os.path.join(W9, "main.tex"), "w").write(s)
    print("wrote reports/wk9/main.tex,", len(s), "characters")


if __name__ == "__main__":
    main()
