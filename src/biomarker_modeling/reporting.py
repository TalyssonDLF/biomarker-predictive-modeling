"""Generate self-contained aggregate research reports (HTML and JSON)."""
import argparse
from html import escape
import json
from pathlib import Path
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_curve, precision_recall_curve


def _pairs(x, y):
    return [[float(a), float(b)] for a, b in zip(x, y)]


def curve_data(y, probabilities):
    fpr, tpr, _ = roc_curve(y, probabilities)
    precision, recall, _ = precision_recall_curve(y, probabilities)
    frac, mean = calibration_curve(y, probabilities, n_bins=10, strategy="quantile")
    return {"roc": _pairs(fpr, tpr), "precision_recall": _pairs(recall, precision),
            "calibration": _pairs(mean, frac)}


def _plot(points, title, x_label, y_label, diagonal=False):
    coords = " ".join(f"{44+280*x:.2f},{190-155*y:.2f}" for x,y in points)
    baseline = '<path d="M44 190 L324 35" stroke="#9ca3af" stroke-dasharray="5 4"/>' if diagonal else ""
    return f'''<figure><figcaption>{escape(title)}</figcaption><svg viewBox="0 0 360 235" role="img" aria-label="{escape(title)}">
<path d="M44 35 V190 H324" stroke="#687585" fill="none"/>{baseline}
<polyline points="{coords}" stroke="#176f83" stroke-width="2.5" fill="none"/>
<g font-size="10" fill="#334155"><text x="40" y="205">0</text><text x="320" y="205">1</text>
<text x="30" y="39">1</text><text x="185" y="224" text-anchor="middle">{escape(x_label)}</text>
<text transform="translate(15 112) rotate(-90)" text-anchor="middle">{escape(y_label)}</text></g></svg></figure>'''


def render_html(report):
    sections = []
    for name, result in report["models"].items():
        rows = "".join(f"<tr><td>{escape(metric)}</td><td>{value:.4f}</td><td>{result['calibrated'][metric]:.4f}</td></tr>"
                       for metric,value in result["raw"].items())
        curves = result["curves"]
        plots = "".join((_plot(curves["roc"], "ROC", "False positive rate", "True positive rate", True),
                         _plot(curves["precision_recall"], "Precision–recall", "Recall", "Precision"),
                         _plot(curves["calibration"], "Calibration", "Mean predicted", "Observed fraction", True)))
        shap = ""
        if "tree_shap" in result:
            items = result["tree_shap"]["mean_absolute_contribution"][:10]
            shap = "<h3>TreeSHAP (raw margin)</h3><ol>" + "".join(
                f"<li>{escape(item['feature'])}: {item['value']:.4f}</li>" for item in items) + "</ol>"
        sections.append(f"<section><h2>{escape(name)}</h2><table><thead><tr><th>Metric</th><th>Raw</th><th>Calibrated</th></tr></thead><tbody>{rows}</tbody></table><div class='plots'>{plots}</div>{shap}</section>")
    partitions = escape(json.dumps(report["partitions"]))
    return '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Biomarker Modeling — Synthetic Research Report</title><style>
body{font:16px system-ui;color:#223044;background:#f4f7fa;margin:0 auto;max-width:1100px;padding:24px}
section{background:white;border:1px solid #dbe3ec;padding:20px;margin:18px 0;border-radius:10px}
h1,h2{letter-spacing:-.025em}table{border-collapse:collapse;width:100%}td,th{padding:8px;text-align:left;border-bottom:1px solid #dbe3ec}
.plots{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px}figure{margin:12px 0}svg{width:100%}
.notice{border-left:4px solid #b45309;padding:12px;background:#fff5df}
</style><h1>Biomarker Predictive Modeling</h1><p>Artificial trajectory experiment · v0.5.0</p>
<p class="notice">Synthetic research only. No disease labels, clinical validation or patient-care use. Curve calibration is evaluated on a small artificial held-out set. SHAP explains model associations, not clinical causality.</p>''' + f"<p>Partitions: {partitions}; seed: {int(report['seed'])}; test prevalence: {report['test_prevalence']:.3f}</p>" + "".join(sections) + "</html>"


def main():
    from .longitudinal_benchmark import run
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patients", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("artifacts/research-report"))
    args = parser.parse_args()
    result = run(seed=args.seed, n_patients=args.patients, extended=args.extended)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/"report.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    (args.output/"report.html").write_text(render_html(result), encoding="utf-8")
    print(f"Research report written to {args.output}")


if __name__ == "__main__":
    main()
