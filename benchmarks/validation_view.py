"""Portable views of the external panel. No remote assets or JavaScript."""

from html import escape

from .summary import TOLERANCE, _direction
from .timed import METHODS, SEEDS
from .timed_report import LABELS, METRICS, TASK_LIMIT
from .validation import LEVELS, SOURCES, TASKS, budgets

COLORS = {"single": "#275492", "stack": "#a44920", "vote": "#006950"}
FILLS = {"single": "#e6eefb", "stack": "#faecdf", "vote": "#d9f3ea"}
SHORT_NAMES = {359970: "Gesture phase", 359981: "Jungle chess"}


def winners(scores):
    direction = _direction(scores["metric"])
    optimum = max(direction * scores[m] for m in METHODS)
    return [m for m in METHODS if optimum - direction * scores[m] <= TOLERANCE]


def _results(stats, task_index, level, seed):
    data = stats[level]["tasks"][task_index]
    return data if seed is None else data["seed_means"][str(seed)]


def _time_flag(stats, task_index, level):
    return "†" if stats[level]["tasks"][task_index]["spread"] > TASK_LIMIT else ""


def overview(stats, seed=None):
    """Report the best independent procedure in each task and budget cell."""
    description = "All three search seeds" if seed is None else f"Search seed {seed}"
    height = 166 + 48 * len(TASKS)
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="970" height="{height}" viewBox="0 0 970 {height}" role="img">',
        f"<title>Best method on each dataset by training budget. {description}.</title>",
        '<rect width="100%" height="100%" rx="14" fill="#f7f9fc"/>',
        '<g font-family="system-ui, sans-serif" fill="#1c3247" font-size="15">',
        '<text x="24" y="40" font-weight="700" font-size="23">Best method by training budget</text>',
        f'<text x="24" y="69">{description} · Ten official folds · Each cell shows the best mean test score</text>',
        '<text x="24" y="108" font-weight="600">OpenML task</text>',
        '<text x="225" y="108" text-anchor="end">Rows</text>',
        '<text x="244" y="108">Metric</text>',
    ]
    for j, k in enumerate(LEVELS):
        svg.append(
            f'<text x="{437 + j * 205}" y="108" font-weight="700" text-anchor="middle">{k}× budget</text>'
        )
    for i, (task, (name, metric)) in enumerate(TASKS.items()):
        y = 124 + i * 48
        if i and i % 3 == 0:
            svg.append(f'<path d="M24 {y - 4}H946" stroke="#b8c5d0"/>')
        svg.extend(
            [
                f'<text x="24" y="{y + 25}" font-weight="600">{escape(SHORT_NAMES.get(task, name))}</text>',
                f'<text x="225" y="{y + 25}" text-anchor="end">{SOURCES[task]["rows"]:,}</text>',
                f'<text x="244" y="{y + 25}">{METRICS[metric]}</text>',
            ]
        )
        for j, k in enumerate(LEVELS):
            scores = _results(stats, i, k, seed)
            best = winners(scores)
            m = best[0]
            x = 340 + j * 205
            label = (LABELS[m] if len(best) == 1 else "Tie") + _time_flag(stats, i, k)
            color, fill = (COLORS[m], FILLS[m]) if len(best) == 1 else ("#415262", "#e2e8ef")
            value = scores[m]
            formatted = f"{value:,.2f}" if abs(value) >= 100 else f"{value:.5f}"
            svg.extend(
                [
                    f'<rect x="{x}" y="{y}" width="194" height="40" rx="5" fill="{fill}"/>',
                    f'<text x="{x + 11}" y="{y + 25}" font-weight="700" fill="{color}">{label}</text>',
                    f'<text x="{x + 181}" y="{y + 25}" text-anchor="end" fill="{color}">{formatted}</text>',
                ]
            )
    svg.append(
        f'<text x="24" y="{height - 18}" fill="#50657b" font-size="14">Budgets scale each task’s base time. ↑ Higher is better. ↓ Lower is better. † Total fit times differ by more than 5%.</text>'
    )
    return "\n".join([*svg, "</g>", "</svg>", ""])


def explorer(stats):
    """Expose the actual per-seed means that drive the result matrix."""
    tabs, panes, rules = [], [], []
    for seed in (None, *SEEDS):
        key = "all" if seed is None else f"seed{seed}"
        label = "All seeds" if seed is None else f"Seed {seed}"
        checked = "checked" if seed is None else ""
        tabs.append(
            f'<input type="radio" name="seed" id="{key}" {checked}><label for="{key}">{label}</label>'
        )
        rules.append(f"#{key}:checked ~ .{key} {{display:block}}")
        lines = [
            f'<section class="{key}" aria-label="{label}">',
            overview(stats, seed),
            (
                "<h2>All three scores</h2><table><thead><tr><th>Dataset</th><th>Metric</th><th>Budget</th>"
                "<th>Target (s/fit)</th><th>FLAML</th><th>Stack</th><th>Vote</th></tr></thead><tbody>"
            ),
        ]
        for i, (t, (name, metric)) in enumerate(TASKS.items()):
            for j, k in enumerate(LEVELS):
                scores = _results(stats, i, k, seed)
                best = winners(scores)
                lines.append('<tr class="start">' if j == 0 else "<tr>")
                if j == 0:
                    lines.append(f'<th rowspan="3">{escape(name)}</th><td rowspan="3">{METRICS[metric]}</td>')
                lines.append(
                    f"<td>{k}×{_time_flag(stats, i, k)}</td><td>{budgets(k)[t]['seconds_per_fit']:.1f}</td>"
                )
                for m in METHODS:
                    style = f' class="{m}"' if m in best else ""
                    lines.append(f"<td{style}>{scores[m]:,.6f}</td>")
                lines.append("</tr>")
        panes.append("\n".join([*lines, "</tbody></table></section>"]))
    rules.extend(f"td.{m} {{color:{COLORS[m]};background:{FILLS[m]};font-weight:bold}}" for m in METHODS)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FLAML 3.1.0 · OpenML validation</title>
<style>
* {{box-sizing:border-box}}
body {{max-width:1060px;margin:36px auto;padding:0 20px 36px;color:#1c3247;font:16px/1.5 system-ui,sans-serif}}
small {{font-weight:700;color:#006950;letter-spacing:1.6px}}
h1,h2 {{line-height:1.2}}
p {{max-width:86ch}}
label {{display:inline-block;border:1px solid #bdcbd9;padding:7px 14px;border-radius:6px;cursor:pointer;margin:4px 4px 14px 0}}
input {{position:absolute;opacity:0;width:1px;height:1px}}
input:checked + label {{background:#1c3247;color:white}}
input:focus-visible + label {{outline:3px solid #cc7012;outline-offset:3px}}
section {{display:none;overflow:auto}}
svg {{min-width:780px;width:100%;height:auto}}
table {{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:14px}}
th,td {{padding:7px 10px;text-align:right;white-space:nowrap}}
th:first-child {{text-align:left;overflow-wrap:anywhere;white-space:normal}}
thead {{background:#1c3247;color:white}}
tr.start {{border-top:1px solid #bdcbd9}}
{" ".join(rules)}
</style></head>
<body><small>OPENML VALIDATION &nbsp; / &nbsp; FLAML 3.1.0</small>
<h1>How does the winner change with time?</h1>
<p>Choose a search seed or average all three. FLAML selects a single model. Stack fits the native FLAML stack.
Vote combines configurations using Caruana selection. Each budget starts a new search.</p>
<p>The time target covers 30 complete fits per method and dataset, shared across seeds and folds.
Individual fits may take more or less time. A dagger (†) flags a spread above 5% in the three
methods’ total training times across all seeds. The primary comparison uses 2× and all seeds.</p>
{"".join(tabs)}
{"".join(panes)}
<p>Scores average the ten official test folds. Bold values lead within 1e-10. All nine tasks are separate from the previous 20-task study.</p>
</body></html>
"""
