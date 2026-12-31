"""Build the self-contained HTML explorer from completed study CSV reports."""

import argparse
import csv
import json
from math import isfinite
from pathlib import Path
from urllib.parse import urlsplit

OUT = Path("results/study69")
PAIR = ("regime", "arm", "comparator")
DATASET = (*PAIR, "key", "name", "metric")
MEASURES = ("score", "seconds_sum", "trials_mean", "members_mean", "warnings_sum")
SIDES = ("arm", "comparator")
VALUES = tuple(f"{side}_{metric}" for side in SIDES for metric in MEASURES)
TOTALS = tuple(f"{side}_{metric}" for side in SIDES for metric in MEASURES[1:])
EFFECT = (
    "signed_improvement",
    "relative_loss_improvement",
    "margin_units",
    "practical_sign",
    "time_spread",
    "matched_time",
)
COLUMNS = {
    "comparisons": (
        *PAIR,
        "scope",
        "cohort",
        "eligible_tasks",
        "complete_tasks",
        "matched_tasks",
        "tasks",
        "wins",
        "ties",
        "losses",
        "net_win_rate",
        "net_win_rate_ci95_low",
        "net_win_rate_ci95_high",
        "seed_reversal_tasks",
        "pooled_time_ratio",
        "pooled_time_spread",
        "pooled_time_within_2pct",
        "holm_p",
        *TOTALS,
    ),
    "datasets": (*DATASET, "complete", "arm_cases", "comparator_cases", *VALUES, *EFFECT),
    "seeds": (*DATASET, "seed", *VALUES, *EFFECT),
}
TEXT = {*DATASET, "scope", "cohort"}


def _value(column, value):
    if value in (None, ""):
        return None
    if column in TEXT:
        return value
    if value in ("True", "False"):
        return value == "True"
    number = float(value)
    if not isfinite(number):
        return "−∞" if number < 0 else "∞" if number > 0 else None
    return int(number) if number.is_integer() else number


def _table(path, columns):
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if not set(PAIR) <= set(reader.fieldnames or ()):
            raise ValueError(f"Expected a study comparison table in {path}.")
        return [columns, [[_value(column, row.get(column)) for column in columns] for row in reader]]


def _source(url):
    parsed = urlsplit(url)
    return url if parsed.scheme in ("https", "http") and parsed.netloc else None


def generate(out_dir=OUT):
    """Embed the study reports and lightweight manifest in an offline page."""
    from .collect import manifest

    data = {name: _table(out_dir / f"{name}.csv", columns) for name, columns in COLUMNS.items()}
    data["tasks"] = {
        key: {
            **{field: meta.get(field) for field in ("name", "rows", "features", "task_id", "split_source")},
            "source": _source(meta.get("url") or ""),
        }
        for key, meta in manifest().items()
    }
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    target = out_dir / "explore.html"
    target.write_text(HTML.replace("__STUDY_DATA__", payload, 1), encoding="utf-8")
    return target


HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FLAML ensemble study</title>
<style>
:root{color-scheme:light;--ink:#172b27;--muted:#52635d;--paper:#f5f4ed;--white:#fffefa;
  --line:#dce1d7;--green:#226650;--teal:#12715b;--sand:#dcd3af;--rose:#a1434a;--black:#0c392e}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.5 system-ui,sans-serif}
a{color:var(--green);text-underline-offset:.2em}a:focus-visible,button:focus-visible,select:focus-visible,
input:focus-visible,summary:focus-visible{outline:2px solid #24a58a;outline-offset:3px}
button,select,input{font:inherit}button{cursor:pointer}h1,h2,p{margin:0}.wrap{max-width:1220px;margin:auto;padding:0 28px}
.banner{background:#123d32;color:#fffefa;padding:25px 0 42px}.banner-inner{display:flex;justify-content:space-between;
  align-items:flex-start;gap:24px}.banner a{color:#cdebdc}.banner h1{font-family:Georgia,serif;font-weight:400;
  font-size:clamp(2.4rem,5.6vw,4.35rem);line-height:1.04;letter-spacing:-.055em;margin:8px 0 14px}
.banner p{color:#dfebe2;max-width:690px}.banner nav{display:flex;gap:18px;white-space:nowrap;margin-top:12px}
.kicker{color:#afddd0!important;font-size:.81rem;font-weight:700;letter-spacing:.06em;text-transform:uppercase}
main{padding-top:23px!important;padding-bottom:38px!important}.panel{background:var(--white);border:1px solid var(--line);
  border-radius:12px;margin-bottom:18px}.filters{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));
  gap:14px;padding:17px 20px}.field{display:grid;gap:6px;min-width:0}.field label{font-size:.84rem;font-weight:700}
select,input{width:100%;padding:8px 10px;background:white;border:1px solid #b9c9c0;border-radius:6px;color:var(--ink)}
[hidden]{display:none!important}.summary{padding:21px}.summary-head,.table-heading{display:flex;align-items:flex-start;
  justify-content:space-between;gap:16px;flex-wrap:wrap}h2{font-size:1.29rem;line-height:1.25;letter-spacing:-.026em}
.muted{color:var(--muted);font-size:.88rem}.outcomes{display:grid;grid-template-columns:repeat(4,1fr);margin:18px 0 13px;
  border:1px solid var(--line);border-radius:8px;overflow:hidden}.outcome{padding:12px 15px;border-right:1px solid var(--line)}
.outcome:last-child{border:0}.outcome b{display:block;font:400 clamp(1.35rem,4vw,2.4rem)/1.07 Georgia,serif;
  font-variant-numeric:tabular-nums}.outcome small{font-weight:600}.win-text{color:var(--teal)}.loss-text{color:var(--rose)}
.ribbon{display:flex;height:9px;overflow:hidden;border-radius:10px;background:var(--line);margin:0 0 12px}.win{background:var(--teal)}
.tie{background:var(--sand)}.loss{background:var(--rose)}.evidence{display:flex;flex-wrap:wrap;gap:6px 20px;color:var(--muted);font-size:.89rem}
.evidence strong{color:var(--ink)}.note{padding:14px 0 0;color:var(--muted);font-size:.88rem}.note summary{cursor:pointer;color:var(--ink);
  font-weight:650}.note p{max-width:800px;margin-top:7px}.table-heading{padding:17px 20px 15px}.table-controls{display:flex;gap:8px;flex-wrap:wrap}
.table-controls input{width:190px}.table-controls select{width:auto}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-size:.87rem;
  font-variant-numeric:tabular-nums;text-align:left}th,td{padding:9px 13px;border-top:1px solid var(--line)}th{background:#eef1e8;
  white-space:nowrap;color:#354b42;font-size:.78rem}tbody tr:nth-child(even){background:#fafbf6}tbody tr:hover{background:#f0f7ef}
.num{text-align:right;white-space:nowrap}.left{min-width:150px}.link{border:0;padding:0;background:none;color:#175a47;text-align:left;
  text-decoration:underline;text-underline-offset:.15em;font-weight:650}.pill{display:inline-block;padding:2px 8px;border-radius:20px;
  font-size:.76rem;white-space:nowrap;font-weight:700}.pill.win-text{background:#dceee4}.pill.loss-text{background:#f4e4e6}
.pill.neutral{background:#eeece1;color:#484c44}.cell-effect{display:flex;justify-content:flex-end;align-items:center;gap:8px}
.axis{width:34px;height:7px;background:linear-gradient(to right,#e5e9dd 47%,#6a7b71 47%,#6a7b71 53%,#e5e9dd 53%);border-radius:3px;position:relative}
.axis i{width:5px;height:9px;position:absolute;top:-1px;border-radius:3px;background:#627269;transform:translateX(-50%)}
.axis i.win{background:var(--teal)}.axis i.loss{background:var(--rose)}.empty{text-align:center;padding:22px;color:var(--muted)}
footer{padding-top:5px;font-size:.87rem}footer,footer nav{display:flex;gap:12px 18px;flex-wrap:wrap}dialog{border:1px solid var(--line);
  border-radius:12px;color:var(--ink);padding:0;background:var(--white);width:min(920px,94vw);max-height:85vh;box-shadow:0 12px 40px #19332d44}
dialog::backdrop{background:#142c28a6}.details-head{display:flex;justify-content:space-between;align-items:flex-start;gap:12px}
.details{padding:20px}.details h3{margin:18px 0 8px;font-size:1rem}.details p{margin:5px 0}.close{border:1px solid var(--line);
  background:white;border-radius:6px;padding:4px 10px;color:var(--ink)}
@media(max-width:680px){.wrap{padding-left:14px;padding-right:14px}.banner-inner{display:block}.banner nav{margin-top:16px}
  .banner{padding:20px 0 26px}.filters,.summary,.table-heading{padding:14px}.outcome{padding:9px 7px}.outcome small{font-size:.71rem}
  .table-controls input{width:155px}th,td{padding:8px 10px}}
</style>
</head>
<body>
<header class="banner"><div class="wrap banner-inner"><div>
  <p class="kicker" id="study-size">Paired development study</p>
  <h1>FLAML ensemble study</h1>
  <p>Compare Caruana voting and native stacking at 15 trials or under a matched total fit-time allowance.</p>
</div><nav aria-label="Study links">
  <a href="../../benchmarks/study69/PROTOCOL.md">Protocol</a>
  <a href="../improvements/REPORT.md">Pilot report</a>
</nav></div></header>
<main class="wrap">
<section class="panel filters" aria-label="Comparison filters">
  <div class="field"><label for="regime">Budget</label><select id="regime"></select></div>
  <div class="field"><label for="arm">Method</label><select id="arm"></select></div>
  <div class="field"><label for="comparator">Comparator</label><select id="comparator"></select></div>
  <div class="field"><label for="scope">Task type</label><select id="scope"></select></div>
  <div class="field" id="cohort-field" hidden><label for="cohort">Time subset</label><select id="cohort"></select></div>
</section>
<section class="panel summary" aria-labelledby="comparison-title" aria-live="polite">
  <div class="summary-head"><div><h2 id="comparison-title">Comparison</h2><p class="muted" id="coverage"></p></div></div>
  <div class="outcomes" id="outcomes"></div><div class="ribbon" id="ribbon" aria-hidden="true"></div>
  <div class="evidence" id="evidence"></div>
  <details class="note"><summary>Thresholds and study design</summary>
    <p>AUC must rise by more than 0.001 for a win. Log loss and RMSE must fall by more than 1% relative to the comparator. A practical loss uses the corresponding negative threshold. One dataset contributes one outcome after averaging folds 0 and 5 across seeds 42, 137 and 2026.</p>
    <p>Time matching uses the sum of six finished fits. A dataset qualifies when the larger total is at most 5% above the smaller. Pooled totals are checked against 2% separately. Both time comparisons are exploratory and cover previously studied datasets.</p>
  </details>
</section>
<section class="panel" aria-labelledby="dataset-title">
  <div class="table-heading"><div><h2 id="dataset-title">Dataset results</h2><p class="muted" id="table-status" aria-live="polite"></p></div>
    <div class="table-controls"><input id="find" type="search" placeholder="Find a dataset" aria-label="Find a dataset">
      <select id="sort" aria-label="Sort datasets"><option value="effect">Sort by effect</option>
        <option value="name">Sort by name</option><option value="time">Sort by fit time</option></select></div></div>
  <div class="scroll"><table><thead id="columns"></thead><tbody id="results"></tbody></table></div>
</section>
<footer><nav aria-label="Data and earlier studies"><a href="datasets.csv">Dataset CSV</a><a href="comparisons.csv">Comparison CSV</a>
  <a href="seeds.csv">Seed CSV</a><a href="../independent/REPORT.md">Original 60 tasks</a>
  <a href="../specialists/REPORT.md">Larger-task study</a></nav></footer>
<dialog id="detail" aria-labelledby="detail-title"></dialog>
<noscript><p>This explorer uses JavaScript to filter the embedded reports. The CSV files are linked above.</p></noscript>
</main>
<script id="study-data" type="application/json">__STUDY_DATA__</script>
<script>
"use strict";
const $ = id => document.getElementById(id);
const data = JSON.parse($("study-data").textContent);
const rows = ([keys, values]) => values.map(row => Object.fromEntries(keys.map((key, i) => [key, row[i]])));
const comparisons = rows(data.comparisons), datasets = rows(data.datasets), seeds = rows(data.seeds);
const methods = {stack:"Native stack",scaled:"Scaled stack",reference:"Reference vote",fast:"Accelerated vote",
  ensemble:"Ensemble guidance",diversity:"Diversity guidance",corrective:"Corrective voting",bootstrap:"Bootstrap vote",
  cost:"Cost-aware vote",conditional:"Conditional vote",combined:"Combined vote"};
const scopes = {all:"All tasks",classification:"All classification",roc_auc:"Binary classification",log_loss:"Multiclass classification",rmse:"Regression"};
const metrics = {roc_auc:"ROC AUC",log_loss:"Log loss",rmse:"RMSE"};
const budget = {trials:"Fixed 15 trials",time:"Matched fit time"};
const cohorts = {matched_time_exploratory:"Within 5% task spread",all_time_exploratory:"All complete pairs"};
const fmt = new Intl.NumberFormat("en",{maximumFractionDigits:4});
const present = value => value !== null && value !== undefined;
const n = value => !present(value) ? "–" : typeof value === "number" ? fmt.format(value) : value;
const signed = value => typeof value === "number" && value > 0 ? `+${n(value)}` : n(value);
const pc = (value, withSign=false) => present(value) ? `${(withSign ? signed : n)(value*100)}%` : "–";
const s = value => present(value) ? `${n(value)} s` : "–";
const node = (tag, text, cls) => {
  const result = document.createElement(tag);
  if(present(text)) result.textContent = text;
  if(cls) result.className = cls;
  return result;
};
function setOptions(select, values, names, preferred) {
  const prior = select.value;
  select.replaceChildren(...values.map(value => {
    const option = node("option", names[value]); option.value = value; return option;
  }));
  if(values.includes(prior)) select.value = prior;
  else if(values.includes(preferred)) select.value = preferred;
}
const get = id => $(id).value;
const scopeIncludes = row => get("scope") === "all" || (get("scope") === "classification" && row.metric !== "rmse") || row.metric === get("scope");
const samePair = row => row.regime === get("regime") && row.arm === get("arm") && row.comparator === get("comparator");
const isTime = () => get("regime") === "time";
const selectedCohort = () => isTime() ? get("cohort") : "fixed_trials";
const winText = row => !present(row.practical_sign) ? "Incomplete" : row.practical_sign > 0 ? "Win" : row.practical_sign < 0 ? "Loss" : "Tie";
const winClass = row => row.practical_sign > 0 ? "win-text" : row.practical_sign < 0 ? "loss-text" : "neutral";
const timeText = row => !present(row.matched_time) ? "–" : row.matched_time ? "Eligible" : "Outside 5%";
function gain(row) {
  if(row.metric === "roc_auc") return signed(row.signed_improvement);
  if(present(row.relative_loss_improvement)) return pc(row.relative_loss_improvement, true);
  return row.signed_improvement === 0 ? "0%" : row.practical_sign < 0 ? "Perfect comparator" : "–";
}
function updateFilters() {
  setOptions($("regime"), Object.keys(budget).filter(key => comparisons.some(row => row.regime===key)), budget, "trials");
  setOptions($("cohort"), Object.keys(cohorts), cohorts, "matched_time_exploratory");
  $("cohort-field").hidden = !isTime();
  const pool = comparisons.filter(row => row.regime===get("regime") && row.cohort===selectedCohort());
  setOptions($("scope"), Object.keys(scopes).filter(key => pool.some(row => row.scope===key)), scopes, "all");
  const scoped = pool.filter(row => row.scope===get("scope"));
  setOptions($("arm"), Object.keys(methods).filter(key => scoped.some(row => row.arm===key)), methods, "bootstrap");
  setOptions($("comparator"), Object.keys(methods).filter(key => scoped.some(row => row.arm===get("arm") && row.comparator===key)), methods, "stack");
  render();
}
function outcomeCard(label, value, cls) {
  const cell = node("div", null, "outcome");
  cell.append(node("b", value, cls), node("small", label)); return cell;
}
function datum(label, content) {
  const item = node("span"); item.append(`${label} `, node("strong", content)); return item;
}
function overview(comparison) {
  const arm = methods[get("arm")], comparator = methods[get("comparator")];
  $("comparison-title").textContent = arm && comparator ? `${arm} vs. ${comparator}` : "No available comparison";
  $("outcomes").replaceChildren(); $("evidence").replaceChildren(); $("ribbon").replaceChildren();
  if(!comparison) { $("coverage").textContent = "There are no reports for the selected filters."; return; }
  const c = comparison;
  $("coverage").textContent = `${n(c.tasks)} of ${n(c.eligible_tasks)} eligible datasets included` +
    (isTime() ? ` · ${n(c.complete_tasks)} complete · ${n(c.matched_tasks)} within 5%` : " · 15 trials per fit");
  $("outcomes").append(outcomeCard("Wins",n(c.wins),"win-text"), outcomeCard("Ties",n(c.ties)),
    outcomeCard("Losses",n(c.losses),"loss-text"),outcomeCard("Net win rate",pc(c.net_win_rate,true)));
  for(const [key, cls] of [["wins","win"],["ties","tie"],["losses","loss"]]) {
    const segment = node("span",null,cls); segment.style.flexGrow = c[key]; $("ribbon").append(segment);
  }
  const evidence = $("evidence");
  if(present(c.net_win_rate_ci95_low)) evidence.append(datum("95% task-bootstrap interval",
    `${pc(c.net_win_rate_ci95_low,true)} to ${pc(c.net_win_rate_ci95_high,true)}`));
  if(c.tasks) evidence.append(datum("Fit time",`${s(c.arm_seconds_sum)} / ${s(c.comparator_seconds_sum)}`),
    datum("Trials per fit",`${n(c.arm_trials_mean)} / ${n(c.comparator_trials_mean)}`),datum("Seed reversals",n(c.seed_reversal_tasks)));
  if(isTime() && present(c.pooled_time_spread)) evidence.append(datum("Pooled time spread",
    `${pc(c.pooled_time_spread)} · ${c.pooled_time_within_2pct ? "within 2%" : "outside 2%"}`));
  if(present(c.holm_p)) evidence.append(datum("Holm-adjusted p (exploratory)", c.holm_p < 0.0001 ? "< 0.0001" : n(c.holm_p)));
}
function cell(row, value, cls) {
  const td = node("td",null,cls); td.append(value instanceof Node ? value : String(value)); row.append(td); return td;
}
function headings(values) {
  const tr = node("tr");
  values.forEach((value,i) => {const th=node("th",value,i>1 ? "num" : null); th.scope="col"; tr.append(th);});
  return tr;
}
function marginCell(row) {
  const figure = node("div",null,"cell-effect");
  const extent = row.margin_units === "−∞" ? -5 : row.margin_units === "∞" ? 5 : row.margin_units;
  if(present(extent)) {
    const axis=node("div",null,"axis"), point=node("i",null,winText(row).toLowerCase());
    axis.title = "Effect in practical thresholds, displayed from −5 to +5";
    point.style.left = `${50 + 10*Math.max(-5,Math.min(5,extent))}%`; axis.append(point); figure.append(axis);
  }
  figure.append(gain(row)); return figure;
}
function datasetTable() {
  const arm = methods[get("arm")], comparator = methods[get("comparator")];
  const columns = ["Dataset", "Metric", arm || "Method", comparator || "Comparator", "Improvement", "Outcome", "Fit time (method / comparator)"];
  if(isTime()) columns.push("Time match");
  $("columns").replaceChildren(headings(columns));
  const query = get("find").trim().toLowerCase();
  const group = datasets.filter(row => samePair(row) && scopeIncludes(row) &&
    (selectedCohort()!=="matched_time_exploratory" || row.matched_time));
  const visible = group.filter(row => `${row.name} ${row.key}`.toLowerCase().includes(query));
  const order = get("sort");
  const ordinal = value => value === "−∞" ? -Number.MAX_VALUE : value === "∞" ? Number.MAX_VALUE : value ?? -Number.MAX_VALUE;
  visible.sort((a,b) => (order==="effect" ? ordinal(b.margin_units)-ordinal(a.margin_units) :
    order==="time" ? (b.arm_seconds_sum || 0)-(a.arm_seconds_sum || 0) : 0) || a.name.localeCompare(b.name));
  const output = $("results"); output.replaceChildren();
  $("table-status").textContent = `${n(visible.length)} of ${n(group.length)} rows shown · select a dataset to inspect seeds`;
  for(const record of visible) {
    const tr = node("tr"), button=node("button",record.name,"link");
    button.type="button"; button.addEventListener("click",()=>detail(record));
    cell(tr,button,"left"); cell(tr,metrics[record.metric]); cell(tr,n(record.arm_score),"num");
    cell(tr,n(record.comparator_score),"num"); cell(tr,marginCell(record),"num");
    cell(tr,node("span",winText(record),`pill ${winClass(record)}`),"num");
    cell(tr,`${s(record.arm_seconds_sum)} / ${s(record.comparator_seconds_sum)}`,"num");
    if(isTime()) cell(tr,present(record.time_spread) ? `${timeText(record)} · ${pc(record.time_spread)}` : "–","num");
    output.append(tr);
  }
  if(!visible.length) {
    const tr=node("tr"), td=cell(tr,"No datasets match the selected filters.","empty"); td.colSpan=columns.length; output.append(tr);
  }
}
function detail(record) {
  const dialog=$("detail"), box=node("div",null,"details"), header=node("div",null,"details-head");
  const title=node("h2",record.name); title.id="detail-title";
  const close=node("button","Close","close"); close.addEventListener("click",()=>dialog.close()); header.append(title,close); box.append(header);
  const task=data.tasks[record.key] || {};
  const info=node("p",`${record.key} · ${metrics[record.metric]}` +
    (present(task.rows) ? ` · ${n(task.rows)} rows · ${n(task.features)} features` : ""),"muted"); box.append(info);
  const links=node("p");
  if(task.source) {const a=node("a","Original dataset"); a.href=task.source; links.append(a);}
  if(Number.isInteger(task.task_id)) {const a=node("a","OpenML task"); a.href=`https://www.openml.org/t/${task.task_id}`;
    if(links.childNodes.length) links.append(" · "); links.append(a);}
  if(links.childNodes.length) box.append(links);
  if(!record.complete) {
    box.append(node("p",`Only ${record.arm_cases} of 6 method fits and ${record.comparator_cases} of 6 comparator fits were available.`));
  } else {
    box.append(node("p",`${winText(record)} · Improvement ${gain(record)}` + (isTime() ? ` · ${timeText(record)} time match` : "")));
    box.append(node("h3","Scores and fit costs"));
    const scroll=node("div",null,"scroll"), table=node("table"), head=node("thead");
    head.append(headings(["Method","Mean score","Total fit time","Mean trials","Mean members","Convergence warnings"])); table.append(head);
    const body=node("tbody");
    for (const [prefix,name] of [["arm",methods[record.arm]],["comparator",methods[record.comparator]]]) {
      const tr=node("tr"); cell(tr,name); cell(tr,n(record[`${prefix}_score`]),"num"); cell(tr,s(record[`${prefix}_seconds_sum`]),"num");
      for(const field of ["trials_mean","members_mean","warnings_sum"]) cell(tr,n(record[`${prefix}_${field}`]),"num"); body.append(tr);
    }
    table.append(body); scroll.append(table); box.append(scroll);
    const paired=seeds.filter(row=>samePair(row)&&row.key===record.key);
    if(paired.length) {
      box.append(node("h3","Seed sensitivity"),node("p","Each seed combines both outer folds.","muted"));
      const scroll=node("div",null,"scroll"), table=node("table"), head=node("thead"), body=node("tbody");
      head.append(headings(["Seed",methods[record.arm],methods[record.comparator],"Outcome","Fit time (method / comparator)"]));
      for(const seed of paired) {
        const tr=node("tr"); cell(tr,String(seed.seed)); cell(tr,n(seed.arm_score),"num"); cell(tr,n(seed.comparator_score),"num");
        cell(tr,node("span",winText(seed),`pill ${winClass(seed)}`),"num");
        cell(tr,`${s(seed.arm_seconds_sum)} / ${s(seed.comparator_seconds_sum)}`,"num"); body.append(tr);
      }
      table.append(head,body); scroll.append(table); box.append(scroll);
    }
  }
  dialog.replaceChildren(box); dialog.showModal(); close.focus();
}
function render() {
  overview(comparisons.find(row => samePair(row) && row.scope===get("scope") && row.cohort===selectedCohort()));
  datasetTable();
}
$("study-size").textContent=`${Object.keys(data.tasks).length} datasets · paired development study`;
for(const id of ["regime","cohort","scope","arm","comparator"]) $(id).addEventListener("change",updateFilters);
$("sort").addEventListener("change",datasetTable); $("find").addEventListener("input",datasetTable);
updateFilters();
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=OUT)
    print(generate(parser.parse_args().directory))


if __name__ == "__main__":
    main()
