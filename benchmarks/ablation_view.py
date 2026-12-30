"""Generate a portable, script-free view of the primary fixed-trial effects."""

import argparse
import json
from html import escape
from pathlib import Path

EFFECTS = {
    "portfolio_main": "Portfolio",
    "selector_main": "Selector",
    "joint": "Both changes",
    "interaction": "Interaction",
}
METRICS = {"roc_auc": "ROC AUC", "log_loss": "Log loss", "rmse": "RMSE"}
COLORS = {1: "positive", 0: "small", -1: "negative"}

STYLE = """
*{box-sizing:border-box}
body{margin:0;color:#142942;background:#f2f5f6;font:16px/1.5 system-ui,sans-serif}
main{max-width:1180px;margin:auto;padding:32px 3vw 60px}
header{border-top:5px solid #16675b;padding-top:18px}
h1{font-size:clamp(28px,4vw,44px);line-height:1.13;letter-spacing:-.03em;margin:8px 0}
h2{font-size:19px;margin:26px 0 10px}
p{max-width:90ch;margin:12px 0 16px}
a{color:#145692}
.kicker,small{font-size:13px;font-weight:650;letter-spacing:.045em}
input{position:absolute;opacity:0}
label{display:inline-block;padding:8px 20px;margin-right:6px;border:1px solid #56718c;
 border-radius:6px;cursor:pointer;background:white;font-weight:650}
input:checked+label{background:#183452;color:white;border-color:#183452}
input:focus-visible+label{outline:3px solid #0564b8;outline-offset:3px}
section{display:none}
#t15:checked~.t15,#t30:checked~.t30{display:block}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(204px,100%),1fr));gap:10px;margin:18px 0}
article,.scroll{background:white;border:1px solid #d5dfe6;border-radius:8px}
article{padding:14px}
article b{display:block;font-size:23px;margin-top:3px}
.scroll{overflow:auto}
table{width:100%;border-collapse:collapse;min-width:780px;font-variant-numeric:tabular-nums}
th,td{text-align:center;border-bottom:1px solid #dbe3e7;padding:8px 12px}
thead{background:#e4ebf0}
th:first-child{text-align:left;width:26%;overflow-wrap:anywhere;max-width:250px}
tbody th{font-weight:550;font-size:14px}
tbody th span{display:block;color:#546472;font-weight:400;font-size:12px}
td{width:18.5%;font-size:14px;font-weight:650}
tr:hover{background:#f2f9fa}
.positive{color:#006953}.negative{color:#a03918}.small{color:#596474}
.track{display:block;position:relative;background:#edf1f3;height:7px;margin:4px 0}
.track:before{content:"";position:absolute;left:50%;width:1px;height:11px;top:-2px;background:#627792}
.track:after{content:"";position:absolute;left:50%;width:var(--width);height:7px;background:currentColor}
.left .track:after{right:50%;left:auto}
footer{padding-top:18px;font-size:14px}
@media print{section{display:block;break-before:page}label,input{display:none}.scroll{overflow:visible}
table{min-width:0}td,th{padding:4px}tr{break-inside:avoid}}
"""


def _cell(effect, margins):
    if effect is not None and effect["units"] == "absolute_loss":
        absolute = f"{effect['change']:+.6g}".replace("-", "−")
        return f'<td title="Zero reference loss">{absolute} abs.</td>'
    if effect is None or effect["practical"] is None:
        return '<td title="Unavailable on the common scale">—</td>'
    change = effect["change"]
    value = f"{change:+.4f}" if effect["units"] == "auc" else f"{change:+.2%}"
    width = min(50, 10 * abs(change) / margins[effect["metric"]][0])
    color = COLORS[effect["practical"]]
    direction = "left" if change < 0 else "right"
    return (
        f'<td class="{color} {direction}">{value.replace("-", "−")}'
        f'<span class="track" style="--width:{width:.2f}%" aria-hidden="true"></span></td>'
    )


def _budget(trials, groups, margins):
    contrasts = groups["all"]["contrasts"]
    tasks = {}
    content = [f'<section class="t{trials}"><h2>{trials} search trials</h2><div class="cards">']
    for key, label in EFFECTS.items():
        stats = contrasts[key]
        for effect in stats["task_results"]:
            name = (effect["panel"], effect["metric"], effect["name"], effect["task_id"])
            tasks.setdefault(name, {})[key] = effect
        n = stats["practical"]
        content.append(f"<article>{label}<b>{n['wins']} / {n['ties']} / {n['losses']}</b></article>")
    content.append("</div>")
    for panel in sorted({task[0] for task in tasks}):
        content.append(f'<h2>{escape(panel.title())} panel</h2><div class="scroll"><table>')
        content.append(
            "<thead><tr><th>Dataset</th>"
            + "".join(f"<th>{name}</th>" for name in EFFECTS.values())
            + "</tr></thead><tbody>"
        )
        for (group, metric, name, task_id), values in sorted(tasks.items()):
            if group != panel:
                continue
            content.append(
                f'<tr><th scope="row">{escape(name)}<span>{METRICS[metric]} · OpenML {task_id}</span></th>'
                + "".join(_cell(values.get(key), margins) for key in EFFECTS)
                + "</tr>"
            )
        content.append("</tbody></table></div>")
    content.append("</section>")
    return "\n".join(content)


def render(summary):
    panels = "\n".join(_budget(t, s, summary["margins"]) for t, s in summary["trials"].items())
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FLAML fixed-trial ablation</title><style>{STYLE}</style></head>
<body><main><header><div class="kicker">FLAML 3.1.0 &nbsp; / &nbsp; FIXED-TRIAL ABLATION</div>
<h1>What changed the predictions?</h1>
<p><strong>Portfolio</strong> measures the average effect of three learned starts instead of the default CFO starts.
<strong>Selector</strong> measures the average effect of replacing the Azure-style vote with the three-member greedy vote.
Both use 15 selection positions.</p></header>
<p><strong>Both changes</strong> adds the two main effects. A positive <strong>interaction</strong> means the portfolio
helps more with the new selector. Interaction is a separate contrast and is never added to the total.</p>
<input id="t15" type="radio" name="budget" checked><label for="t15">15 trials</label>
<input id="t30" type="radio" name="budget"><label for="t30">30 trials</label>
<p>Counts below show <strong class="positive">positive</strong> / <strong class="small">within margin</strong> /
<strong class="negative">negative</strong> effects across datasets.
Bars extend one fifth of the distance from zero to the edge per practical margin and stop at five margins.
Numbers show the full effect.</p>
<p>The margin is 0.001 for absolute AUC change and 1% for loss reduction relative to CFO with the Azure-style vote.
Each task averages three seeds within each of ten folds.</p>
{panels}
<footer>Equal trial counts allow different training costs. The report includes uncertainty and time measurements.
<a href="REPORT.md">Read the report</a> · <a href="paired.csv">Paired results</a></footer>
</main></body></html>
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("results/ablation"))
    directory = parser.parse_args(argv).directory
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    (directory / "effects.html").write_text(render(summary), encoding="utf-8")


if __name__ == "__main__":
    main()
