"""Build the offline explorer from the selected study fits."""

import argparse
import json
from pathlib import Path
from statistics import mean

from . import ARMS, CASES, OUT, stats

LABELS = {
    "single": "Best single model",
    "stack": "Native FLAML stack",
    "original": "Original Caruana vote",
    "fast": "Accelerated Caruana vote",
    "guard": "Vote with single-model check",
    "continuous": "Continuous weights",
    "metric": "Metric-specific weights",
    "regularized": "Regularized weights",
    "repeated": "Repeated-validation vote",
    "repeat_reg": "Repeated regularized weights",
    "stable": "Stability-gated weights",
    "full": "Full weight procedure",
    "blend": "Equal stack and vote blend",
}


def _data(rows):
    grouped, datasets = stats._group_runs(rows)
    result = []
    for key, (panel, name, metric) in datasets.items():
        fits = {}
        for regime in stats.REGIMES:
            for arm in ARMS:
                cases = grouped.get((regime, key, arm), {})
                if not cases:
                    continue
                entry = {"cases": len(cases)}
                if len(cases) == len(CASES):
                    observations = [cases[case] for case in CASES]
                    totals = stats._fit_totals(observations)
                    entry.update(
                        score=mean(float(row["score"]) for row in observations),
                        seconds=totals["seconds_sum"],
                        trials=totals["trials_mean"],
                        members=totals["members_mean"],
                    )
                fits.setdefault(regime, {})[arm] = entry
        result.append({"key": key, "panel": panel, "name": name, "metric": metric, "fits": fits})
    return {"datasets": result, "expected": stats.PANEL_COUNTS, "arms": LABELS, "cases": len(CASES)}


def generate(runs=OUT / "runs.csv", output=OUT / "explore.html"):
    """Write a standalone HTML file and return its path."""
    data = _data(stats.read_runs(runs))
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    output = Path(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(HTML.replace("__STUDY_DATA__", payload, 1), encoding="utf-8")
    return output


HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FLAML ensemble weight study</title>
<style>
:root { color-scheme:light; --ink:#192438; --muted:#4e5e71; --page:#f4f6fb; --line:#d6deea;
  --surface:#fff; --accent:#284b9c; --win:#076747; --tie:#59677a; --loss:#aa3439; }
* { box-sizing:border-box; }
body { margin:0; color:var(--ink); background:var(--page); font:15px/1.5 system-ui,sans-serif; }
.wrap { max-width:1376px; margin:auto; padding-inline:clamp(16px,4vw,48px); }
header { background:#142746; color:white; padding-block:clamp(28px,5vw,53px); }
h1,h2,p { margin:0; }
h1 { font-size:clamp(2rem,4.7vw,3.8rem); line-height:1.04; letter-spacing:-.055em; }
header p { color:#dce7fa; margin-top:12px; max-width:74ch; }
main { padding-block:24px 36px; }
section { margin-bottom:16px; background:var(--surface); border:1px solid var(--line); border-radius:12px; }
h2 { font-size:1.23rem; line-height:1.2; letter-spacing:-.025em; }
label { display:block; font-size:.84rem; font-weight:650; }
select,input,button { font:inherit; color:var(--ink); }
select,input { width:100%; min-width:0; margin-top:4px; padding:8px 10px; border:1px solid #aebbd0;
  border-radius:6px; background:white; }
button { cursor:pointer; padding:8px 12px; background:#e9effb; border:1px solid #aebfe2; border-radius:6px; }
:focus-visible { outline:3px solid #426bd0; outline-offset:3px; }
[hidden] { display:none !important; }
.filters { display:grid; grid-template-columns:repeat(12,minmax(0,1fr)); gap:13px 15px; padding:18px 20px; }
.filters > div { grid-column:span 3; min-width:0; }
.filters .method { grid-column:span 5; }
.filters .swap { grid-column:span 2; justify-self:start; align-self:end; }
.summary,.notes { padding:18px 20px; }
.subtle { color:var(--muted); font-size:.89rem; }
.outcomes { display:flex; flex-wrap:wrap; gap:4px 34px; margin:13px 0 8px; padding:0; }
.outcomes div { display:grid; grid-template-columns:auto auto; align-items:baseline; gap:8px; }
.outcomes dt { order:1; font-weight:650; }
.outcomes dd { margin:0; font-size:1.65rem; font-weight:700; font-variant-numeric:tabular-nums; }
.wins { color:var(--win); } .ties { color:var(--tie); } .losses { color:var(--loss); }
.bar { display:flex; height:8px; background:#e4e9f1; border-radius:6px; overflow:hidden; margin-bottom:12px; }
.bar span:nth-child(1) { background:var(--win); } .bar span:nth-child(2) { background:#9eabbd; }
.bar span:nth-child(3) { background:var(--loss); }
.summary p+p { margin-top:4px; }
.table-heading { padding:16px 20px 11px; }
.table-heading p { margin-top:5px; }
.table-scroll { overflow:auto; border-radius:0 0 12px 12px; }
table { border-collapse:collapse; width:100%; font-size:.88rem; font-variant-numeric:tabular-nums; }
th,td { padding:9px 12px; border-top:1px solid var(--line); text-align:left; }
thead th { background:#eaf0fa; color:#293a55; font-size:.79rem; white-space:nowrap; }
tbody tr:nth-child(even) { background:#f8faff; }
tbody th { min-width:182px; font-weight:650; }
tbody td:first-of-type { white-space:nowrap; }
small { display:block; font-size:.78rem; font-weight:400; color:var(--muted); }
.number { text-align:right; white-space:nowrap; }
.empty { padding:22px; text-align:center; color:var(--muted); }
.notes h2 { margin-bottom:6px; }
.notes p+p { margin-top:6px; }
@media (max-width:760px) {
  .filters { grid-template-columns:repeat(2,minmax(0,1fr)); }
  .filters > div,.filters .method { grid-column:span 1; }
  .filters .swap { grid-column:span 2; }
}
@media (max-width:440px) {
  .filters .method { grid-column:span 2; }
  .outcomes { column-gap:16px; }
}
</style>
</head>
<body>
<header><div class="wrap">
  <h1>FLAML ensemble weight study</h1>
  <p>Compare 13 procedures across 105 previously studied datasets using fixed trials or measured training time.</p>
</div></header>
<main class="wrap">
<section aria-label="Comparison filters">
  <form class="filters" id="filters">
    <div class="method"><label for="arm">Method</label><select id="arm"></select></div>
    <div class="method"><label for="comparator">Comparator</label><select id="comparator"></select></div>
    <button class="swap" id="swap" type="button">Swap methods</button>
    <div><label for="regime">Budget</label><select id="regime">
      <option value="trials">Fixed 15 trials</option><option value="time">Training time</option>
    </select></div>
    <div><label for="metric">Metric</label><select id="metric">
      <option value="all">All metrics</option><option value="roc_auc">ROC AUC</option>
      <option value="log_loss">Log loss</option><option value="rmse">RMSE</option>
    </select></div>
    <div><label for="panel">Dataset panel</label><select id="panel">
      <option value="all">Both panels</option><option value="study69">69-task study</option>
      <option value="confirm">36-task classification study</option>
    </select></div>
    <div><label for="dataset">Dataset search</label><input id="dataset" type="search" placeholder="Name or dataset ID"></div>
    <div id="cohort-field" hidden><label for="cohort">Timed dataset pairs</label><select id="cohort">
      <option value="matched">Within 5% per dataset</option><option value="all">All pairs</option>
    </select></div>
  </form>
</section>
<section class="summary" aria-labelledby="comparison-title">
  <h2 id="comparison-title">Paired outcomes</h2>
  <dl class="outcomes">
    <div class="wins"><dt>Wins</dt><dd id="wins">0</dd></div>
    <div class="ties"><dt>Ties</dt><dd id="ties">0</dd></div>
    <div class="losses"><dt>Losses</dt><dd id="losses">0</dd></div>
  </dl>
  <div class="bar" aria-hidden="true"><span></span><span></span><span></span></div>
  <p id="coverage" class="subtle" aria-live="polite"></p>
  <p id="timing" class="subtle" hidden></p>
</section>
<section aria-labelledby="dataset-title">
  <div class="table-heading">
    <h2 id="dataset-title">Dataset results</h2>
    <p class="subtle" id="table-note">Scores are means over six fits. Positive improvement favors the selected method. Paired costs show the method first.</p>
  </div>
  <div class="table-scroll" tabindex="0" role="region" aria-label="Scrollable dataset results">
    <table aria-describedby="table-note">
      <thead><tr>
        <th scope="col">Dataset</th><th scope="col">Metric</th>
        <th scope="col" class="number" id="arm-column">Method score</th>
        <th scope="col" class="number" id="comparator-column">Comparator score</th>
        <th scope="col" class="number">Improvement</th><th scope="col">Outcome</th>
        <th scope="col" class="number">Fit seconds</th><th scope="col" class="number">Time gap</th>
        <th scope="col" class="number">Trials / fit</th><th scope="col" class="number">Members / fit</th>
      </tr></thead>
      <tbody id="results"></tbody>
    </table>
  </div>
</section>
<section class="notes" aria-labelledby="interpretation">
  <h2 id="interpretation">Reading the comparisons</h2>
  <p>Each dataset contributes one outcome after averaging two folds and three seeds. Higher ROC AUC is better and lower log loss or RMSE is better. A practical win requires an AUC gain above 0.001 or a loss reduction above 1% relative to the comparator. A practical loss uses the opposite threshold.</p>
  <p>Time matching compares the measured sums for the two selected methods. A dataset pair qualifies at a gap of 5% or less. A matched comparison of the full selected scope requires complete coverage and a pooled gap of 2% or less. The totals cover six fits and provide no per-fit time guarantee.</p>
  <p>Both panels use previously studied datasets. The explorer shows descriptive results for the current filters. The study's comparison tables contain the six primary tests, Holm adjustment and bootstrap intervals.</p>
</section>
<noscript><p>Enable JavaScript to filter the embedded results.</p></noscript>
</main>
<script type="application/json" id="study-data">__STUDY_DATA__</script>
<script>
"use strict";
const $ = id => document.getElementById(id);
const study = JSON.parse($("study-data").textContent);
const metricLabels = {roc_auc:"ROC AUC", log_loss:"Log loss", rmse:"RMSE"};
const panels = {study69:"69-task study", confirm:"36-task classification study"};
const format = new Intl.NumberFormat("en", {maximumSignificantDigits:7});
const formatPercent = new Intl.NumberFormat("en", {style:"percent", maximumFractionDigits:2});
const number = value => value == null ? "—" : format.format(value);
const percent = value => value == null ? "—" : formatPercent.format(value);
const positive = (value, formatter) => `${value > 0 ? "+" : ""}${formatter(value)}`;
const element = (tag, text, className) => {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  return node;
};
const fitsComplete = (first, second) => first?.cases === study.cases && second?.cases === study.cases;
const gap = (first, second) => Math.max(first, second) / Math.min(first, second) - 1;
const within = (first, second, limit) => Math.max(first, second) <= Math.min(first, second) * (1 + limit);

function sum(values) {
  let total = 0;
  let correction = 0;
  for (const value of values) {
    const next = total + value;
    correction += total >= value ? (total - next) + value : (value - next) + total;
    total = next;
  }
  return total + correction;
}

function paired(dataset, regime, arm, comparator) {
  const first = dataset.fits[regime]?.[arm];
  const second = dataset.fits[regime]?.[comparator];
  if (!fitsComplete(first, second)) return {dataset, first, second, complete:false};
  const auc = dataset.metric === "roc_auc";
  const change = auc ? first.score - second.score : second.score - first.score;
  const gain = auc ? change : second.score ? change / second.score : first.score ? -Infinity : 0;
  const units = gain / (auc ? 0.001 : 0.01);
  const rounded = Number(units.toFixed(12));
  return {
    dataset, first, second, complete:true, gain,
    outcome: rounded > 1 ? "wins" : rounded < -1 ? "losses" : "ties",
    timeGap:gap(first.seconds, second.seconds), timeMatched:within(first.seconds, second.seconds, 0.05),
  };
}

function plannedCount(panel, metric) {
  return Object.entries(study.expected)
    .filter(([name]) => panel === "all" || panel === name)
    .flatMap(([, counts]) => Object.entries(counts))
    .filter(([name]) => metric === "all" || metric === name)
    .reduce((count, [, value]) => count + value, 0);
}

function drawRow(pair, timed) {
  const {dataset, first, second, complete, outcome, gain, timeGap, timeMatched} = pair;
  const tr = document.createElement("tr");
  const title = element("th", dataset.name);
  title.scope = "row";
  title.append(element("small", `${dataset.key} · ${panels[dataset.panel]}`));
  let gainText = "—";
  let result = `Incomplete (${first?.cases ?? 0}/${second?.cases ?? 0} fits)`;
  if (complete) {
    gainText = gain === -Infinity ? "Perfect comparator" : positive(gain, dataset.metric === "roc_auc" ? number : percent);
    result = {wins:"Win", ties:"Tie", losses:"Loss"}[outcome];
  }
  const pairValue = field => complete ? `${number(first[field])} / ${number(second[field])}` : "—";
  const timeText = !complete ? "—" : `${percent(timeGap)}${timed && !timeMatched ? " · Outside 5%" : ""}`;
  tr.append(title, element("td", metricLabels[dataset.metric]), element("td", number(first?.score), "number"),
    element("td", number(second?.score), "number"), element("td", gainText, "number"), element("td", result, outcome),
    element("td", pairValue("seconds"), "number"), element("td", timeText, "number"),
    element("td", pairValue("trials"), "number"), element("td", pairValue("members"), "number"));
  return tr;
}

function render() {
  const {arm, comparator, regime, metric, panel, dataset, cohort} = $("filters").elements;
  const query = dataset.value.trim().toLowerCase();
  const matches = study.datasets.filter(row => (metric.value === "all" || metric.value === row.metric)
    && (panel.value === "all" || panel.value === row.panel)
    && `${row.key} ${row.name}`.toLowerCase().includes(query));
  const rows = matches.map(row => paired(row, regime.value, arm.value, comparator.value));
  const expected = query ? rows.length : plannedCount(panel.value, metric.value);
  const timed = regime.value === "time";
  const complete = rows.filter(row => row.complete);
  const qualified = complete.filter(row => row.timeMatched);
  const inCohort = timed && cohort.value === "matched";
  const shown = inCohort ? qualified : rows;
  const outcomes = inCohort ? qualified : complete;
  const counts = {wins:0, ties:0, losses:0};
  for (const row of outcomes) counts[row.outcome]++;
  Object.entries(counts).forEach(([name, count], index) => {
    $(name).textContent = count;
    document.querySelectorAll(".bar span")[index].style.width = percent(outcomes.length ? count / outcomes.length : 0);
  });
  $("cohort-field").hidden = !timed;
  $("timing").hidden = !timed;
  $("coverage").textContent = `${complete.length} of ${expected} dataset pairs complete`
    + (timed ? ` · ${qualified.length} of ${expected} within 5% · ${outcomes.length} included in outcomes` : "");
  if (timed) {
    const left = sum(outcomes.map(row => row.first.seconds));
    const right = sum(outcomes.map(row => row.second.seconds));
    const pooled = outcomes.length ? within(left, right, 0.02) : false;
    const overall = expected > 0 && qualified.length === expected && pooled;
    const pooledText = outcomes.length
      ? `The pooled gap for included pairs is ${percent(gap(left, right))}, ${pooled ? "within" : "outside"} 2%.`
      : "The pooled time gap is unavailable.";
    $("timing").textContent = `${pooledText} The selected scope ${overall ? "meets" : "misses"} the time criteria.`;
  }
  $("arm-column").textContent = `${study.arms[arm.value]} score`;
  $("comparator-column").textContent = `${study.arms[comparator.value]} score`;
  const table = $("results");
  if (shown.length) {
    table.replaceChildren(...shown.map(row => drawRow(row, timed)));
  } else {
    const empty = document.createElement("tr");
    const message = element("td", "No dataset pairs in this view.", "empty");
    message.colSpan = 10;
    empty.append(message);
    table.replaceChildren(empty);
  }
}

function setDistinctMethods() {
  const arm = $("arm");
  const comparator = $("comparator");
  for (const option of arm.options) option.disabled = option.value === comparator.value;
  for (const option of comparator.options) option.disabled = option.value === arm.value;
}

for (const id of ["arm", "comparator"]) {
  const select = $(id);
  for (const [value, label] of Object.entries(study.arms)) {
    const option = element("option", label);
    option.value = value;
    select.append(option);
  }
}
$("arm").value = "full";
$("comparator").value = "stack";
if (!study.datasets.some(row => row.fits.trials)) $("regime").value = "time";
$("filters").addEventListener("submit", event => event.preventDefault());
$("filters").addEventListener("change", () => { setDistinctMethods(); render(); });
$("dataset").addEventListener("input", render);
$("swap").addEventListener("click", () => {
  const previous = $("arm").value;
  $("arm").value = $("comparator").value;
  $("comparator").value = previous;
  setDistinctMethods();
  render();
});
setDistinctMethods();
render();
</script>
</body>
</html>
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=OUT / "runs.csv")
    parser.add_argument("--out", type=Path, default=OUT / "explore.html")
    args = parser.parse_args(argv)
    print(generate(args.runs, args.out))


if __name__ == "__main__":
    main()
