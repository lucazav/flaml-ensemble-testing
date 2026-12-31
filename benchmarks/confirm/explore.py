"""Build the offline classification-results explorer from the published CSVs."""

import argparse
import csv
import json
from pathlib import Path

from ..study69.explore import COLUMNS as STUDY_COLUMNS
from ..study69.explore import _source, _table

OUT = Path("results/confirm")
COLUMNS = STUDY_COLUMNS | {
    "comparisons": (
        *STUDY_COLUMNS["comparisons"],
        "arm_mean",
        "comparator_mean",
        "mean_improvement",
        "mean_ci95_low",
        "mean_ci95_high",
        "holm_family_size",
        "superiority",
    )
}
SOURCE_FIELDS = ("name", "rows", "features", "classes", "group", "target", "notes")
_COHORT = {
    "fixed_trials": "fixed",
    "matched_time_exploratory": "matched",
    "all_time_exploratory": "complete",
}


def generate(out_dir=OUT):
    """Embed the comparison, dataset, seed, and source records in one HTML file."""
    data = {name: _table(out_dir / f"{name}.csv", columns) for name, columns in COLUMNS.items()}
    columns, summaries = data["comparisons"]
    cohort = columns.index("cohort")
    for row in summaries:
        row[cohort] = _COHORT[row[cohort]]
    with (out_dir / "sources.csv").open(newline="", encoding="utf-8") as file:
        sources = csv.DictReader(file)
        if not {"key", "url", *SOURCE_FIELDS} <= set(sources.fieldnames or ()):
            raise ValueError("sources.csv is missing dataset metadata")
        data["tasks"] = {
            row["key"]: {**{field: row[field] for field in SOURCE_FIELDS}, "source": _source(row["url"])}
            for row in sources
        }
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    target = out_dir / "explore.html"
    target.write_text(HTML.replace("__CONFIRM_DATA__", payload, 1), encoding="utf-8")
    return target


HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Independent FLAML classification results</title>
<style>
:root{color-scheme:light;--ink:#172a27;--muted:#4b625c;--paper:#f0f3ef;--surface:#fff;
 --line:#d5e0d9;--green:#146653;--loss:#98464a;--nav:#114239;--win-bg:#ddf0e7;--loss-bg:#f9e4e6;--tie-bg:#efe9d4}
*{box-sizing:border-box}body{margin:0;color:var(--ink);background:var(--paper);font:15px/1.53 system-ui,sans-serif}
.wrap{max-width:1180px;margin:auto;padding:0 24px}header{background:var(--nav);color:white;padding:36px 0 42px}
.masthead{display:grid;grid-template-columns:1fr auto;gap:24px;align-items:start}.masthead nav{padding-top:7px}
header p{max-width:690px;color:#dcece4}header a{color:#dcece4}h1,h2,p{margin:0}
h1{font:400 clamp(2.1rem,5vw,4rem)/1.07 Georgia,serif;letter-spacing:-.045em;margin-bottom:12px}
h2{font-size:1.26rem;line-height:1.23;letter-spacing:-.018em}a{color:var(--green);text-underline-offset:.18em}
a:focus-visible,button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid #228a70;outline-offset:3px}
main{padding-top:22px!important;padding-bottom:26px!important}.panel{background:var(--surface);border:1px solid var(--line);border-radius:11px;margin-bottom:16px}
.filters{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:13px;padding:15px 19px}
label{display:block;font-size:.81rem;font-weight:690;margin-bottom:5px}input,select,button{font:inherit}
input,select{width:100%;border:1px solid #bacbc2;border-radius:6px;padding:7px 9px;background:#fff;color:var(--ink)}
[hidden]{display:none!important}.overview{padding:18px 20px}.muted{color:var(--muted);font-size:.87rem}
.cards{display:grid;grid-template-columns:1.5fr repeat(3,1fr);margin:16px 0 10px;border:1px solid var(--line);border-radius:7px;overflow:hidden}
.card{min-width:0;padding:10px 12px;border-right:1px solid var(--line)}.card:last-child{border:0}.card b{display:block;
font:400 clamp(1.35rem,3vw,2.1rem)/1.15 Georgia,serif;font-variant-numeric:tabular-nums}.card small{font-weight:620}
.positive{color:var(--green)}.negative{color:var(--loss)}.ribbon{display:flex;height:7px;border-radius:6px;overflow:hidden;background:var(--line);margin:0 0 13px}
.ribbon .win{background:#207960}.ribbon .loss{background:#a64d51}.ribbon .tie{background:#d7c999}.facts{display:flex;flex-wrap:wrap;gap:7px 17px}
.facts span{color:var(--muted);font-size:.85rem}.facts strong{color:var(--ink)}.thresholds{margin-top:11px}.section-head{padding:16px 20px 12px;
 display:flex;gap:14px;justify-content:space-between;align-items:flex-start;flex-wrap:wrap}.section-head p{margin-top:5px}.controls{display:flex;gap:7px;flex-wrap:wrap}
.controls input{width:185px}.controls select{width:auto}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-size:.86rem;
 font-variant-numeric:tabular-nums;text-align:left}th,td{border-top:1px solid var(--line);padding:9px 13px}
th{background:#edf3ee;color:#36544a;white-space:nowrap}tbody tr:nth-child(even){background:#f7faf7}.numeric{text-align:right;white-space:nowrap}
.dataset{min-width:160px}.link{border:0;padding:0;background:none;color:var(--green);cursor:pointer;text-align:left;
 text-decoration:underline;text-underline-offset:.16em;font-weight:650}.pill{display:inline-block;padding:2px 8px;border-radius:20px;
 font-size:.77rem;white-space:nowrap;font-weight:670}.pill.positive{background:var(--win-bg)}.pill.negative{background:var(--loss-bg)}.pill.neutral{background:var(--tie-bg)}
.empty{text-align:center;padding:20px;color:var(--muted)}footer nav{display:flex;gap:12px 17px;flex-wrap:wrap;font-size:.88rem}
dialog{border:1px solid var(--line);border-radius:11px;color:var(--ink);width:min(920px,94vw);max-height:86vh;padding:0}
dialog::backdrop{background:#16322e9c}.detail{padding:20px}.detail h3{margin:17px 0 7px;font-size:1rem}
.detail p{margin:5px 0}.detail-head{display:flex;justify-content:space-between;gap:13px;align-items:flex-start}
.close{border:1px solid var(--line);background:white;border-radius:6px;padding:4px 10px;cursor:pointer}
@media(max-width:680px){.wrap{padding-left:12px;padding-right:12px}header{padding:22px 0 28px}.masthead{grid-template-columns:1fr;gap:8px}
 .overview,.section-head,.filters{padding:13px}.card{padding:8px 6px}.cards small{font-size:.72rem}td,th{padding:8px 10px}.controls input{width:155px}}
</style>
</head>
<body>
<header><div class="wrap masthead"><div>
  <h1>Independent FLAML classification results</h1>
  <p>Compare accelerated Caruana voting with native and scaled stacking on <span id="panel-size">new</span> datasets.</p>
</div><nav aria-label="Study links"><a href="REPORT.md">Study report</a> · <a href="DETAILS.md">All sources</a> · <a href="../../benchmarks/confirm/PROTOCOL.md">Protocol</a></nav></div></header>
<main class="wrap">
  <section class="panel filters" aria-label="Comparison filters">
    <div><label for="contrast">Comparison</label><select id="contrast">
      <option value="fast:stack" selected>Accelerated vote vs. native stack</option>
      <option value="fast:scaled">Accelerated vote vs. scaled stack</option>
      <option value="scaled:stack">Scaled stack vs. native stack</option>
    </select></div>
    <div><label for="scope">Task type</label><select id="scope">
      <option value="log_loss" selected>Multiclass classification</option><option value="roc_auc">Binary classification</option>
      <option value="all">All classification tasks</option>
    </select></div>
    <div><label for="regime">Resource budget</label><select id="regime">
      <option value="trials" selected>Fixed 15 trials</option><option value="time">Matched total fit time</option>
    </select></div>
    <div id="cohort-field" hidden><label for="cohort">Timed pairs</label><select id="cohort">
      <option value="matched" selected>Within 5% per dataset</option><option value="complete">All complete pairs</option>
    </select></div>
  </section>
  <section class="panel overview" aria-labelledby="summary-title" aria-live="polite">
    <h2 id="summary-title">Comparison summary</h2><p class="muted" id="coverage"></p>
    <div class="cards" id="cards"></div><div class="ribbon" id="ribbon" aria-hidden="true"></div><div class="facts" id="facts"></div>
    <p class="muted thresholds">Positive improvements favor the first method. A practical win requires over 1% lower log loss or over 0.001 higher ROC AUC.</p>
  </section>
  <section class="panel" aria-labelledby="primary-title">
    <div class="section-head"><div><h2 id="primary-title">Four primary multiclass comparisons</h2>
      <p class="muted">These rows always show the accelerated vote against each stack. Positive differences mean lower log loss for voting. The two-sided Wilcoxon tests share one Holm correction across both stacking controls and both budgets.</p></div></div>
    <div class="scroll"><table><thead id="primary-head"></thead><tbody id="primary"></tbody></table></div>
  </section>
  <section class="panel" aria-labelledby="dataset-title">
    <div class="section-head"><div><h2 id="dataset-title">Paired dataset results</h2><p id="status" class="muted" aria-live="polite"></p></div>
      <div class="controls"><input id="find" type="search" placeholder="Find a dataset" aria-label="Find a dataset">
        <select id="sort" aria-label="Sort datasets"><option value="name">Sort by name</option><option value="effect">Sort by practical margin</option>
          <option value="time">Sort by fit time</option></select></div></div>
    <div class="scroll"><table><thead id="dataset-head"></thead><tbody id="datasets"></tbody></table></div>
  </section>
  <footer><nav aria-label="Download study tables"><a href="comparisons.csv">Comparisons CSV</a><a href="datasets.csv">Datasets CSV</a>
    <a href="seeds.csv">Seeds CSV</a><a href="sources.csv">Sources CSV</a><a href="subgroups.csv">Subgroups CSV</a></nav></footer>
  <dialog id="detail" aria-labelledby="detail-title"></dialog>
  <noscript><p>Enable JavaScript to filter the embedded results. The CSV files are linked above.</p></noscript>
</main>
<script id="study-data" type="application/json">__CONFIRM_DATA__</script>
<script>
"use strict";
const $ = id => document.getElementById(id);
const data = JSON.parse($("study-data").textContent);
const unpack = ([fields, records]) => records.map(record => Object.fromEntries(fields.map((field,i) => [field,record[i]])));
const comparisons = unpack(data.comparisons), datasets = unpack(data.datasets), seeds = unpack(data.seeds);
const names = {fast:"Accelerated vote",stack:"Native stack",scaled:"Scaled stack"};
const metric = {log_loss:"Log loss",roc_auc:"ROC AUC"};
const budget = {trials:"Fixed 15 trials",time:"Matched fit time"};
const fmt = new Intl.NumberFormat("en",{maximumFractionDigits:5});
const put = (tag, text, cls) => {
  const el = document.createElement(tag); if (text != null) el.textContent = text; if (cls) el.className = cls; return el;
};
const num = value => value == null ? "–" : typeof value === "number" ? fmt.format(value) : value;
const signed = value => typeof value === "number" && value > 0 ? `+${num(value)}` : num(value);
const pc = value => value == null ? "–" : `${num(100*value)}%`;
const seconds = value => value == null ? "–" : `${num(value)} s`;
const pvalue = value => value != null && value < 0.00001 ? "< 0.00001" : num(value);
const outcome = value => value == null ? "Incomplete" : value > 0 ? "Win" : value < 0 ? "Loss" : "Tie";
const hue = value => value > 0 ? "positive" : value < 0 ? "negative" : "neutral";
const timeStatus = row => row.time_spread == null ? "–" : `${pc(row.time_spread)} · ${row.matched_time ? "Within 5%" : "Outside 5%"}`;
const pairLabel = row => `${names[row.arm]} vs. ${names[row.comparator]}`;
const isTime = () => $("regime").value === "time";
const cohort = () => isTime() ? $("cohort").value : "fixed";
const samePair = row => row.regime === $("regime").value && `${row.arm}:${row.comparator}` === $("contrast").value;
const inScope = row => $("scope").value === "all" || row.metric === $("scope").value;
const primary = row => row.scope === "log_loss" && row.arm === "fast" && row.holm_family_size === 4;
function cells(parent, values) {
  const row=put("tr");
  for(const [text,cls] of values) {
    const el=put("td",null,cls); if(text instanceof Node) el.append(text); else el.textContent=text; row.append(el);
  }
  parent.append(row); return row;
}
function headers(parent, fields) {
  const tr=put("tr");
  for(const [text,cls] of fields) {const th=put("th",text,cls); th.scope="col"; tr.append(th);}
  parent.replaceChildren(tr);
}
function card(label, value, cls) {
  const el=put("div",null,"card"); el.append(put("b",value,cls),put("small",label)); return el;
}
function fact(label, value) {
  const el=put("span"); el.append(`${label} `,put("strong",value)); return el;
}
function overview(current) {
  $("cards").replaceChildren(); $("ribbon").replaceChildren(); $("facts").replaceChildren();
  if(!current) {
    $("summary-title").textContent="Comparison summary";
    $("coverage").textContent="No results for the selected comparison.";
    return;
  }
  $("summary-title").textContent=pairLabel(current);
  $("coverage").textContent=`${num(current.tasks)} of ${num(current.eligible_tasks)} eligible datasets included` +
    (isTime() ? ` · ${num(current.matched_tasks)} within the 5% time rule` : " · 15 trials per fit");
  const mean = current.mean_improvement;
  $("cards").append(
    current.scope === "all" ? card("Net win rate",pc(current.net_win_rate),hue(current.net_win_rate)) :
      card(`Mean ${metric[current.scope]} improvement`,signed(mean),hue(mean)),
    card("Wins",num(current.wins),"positive"),card("Ties",num(current.ties)),card("Losses",num(current.losses),"negative"));
  for(const [key, cls] of [["wins","win"],["ties","tie"],["losses","loss"]]) {
    const el=put("span",null,cls); el.style.flexGrow=current[key] || 0; $("ribbon").append(el);
  }
  const facts=$("facts");
  if(mean != null) facts.append(fact("Means (first / second)", `${num(current.arm_mean)} / ${num(current.comparator_mean)}`));
  if(mean != null) facts.append(fact("95% task-bootstrap interval",`${signed(current.mean_ci95_low)} to ${signed(current.mean_ci95_high)}`));
  if(current.tasks) facts.append(fact("Total fit time (first / second)",`${seconds(current.arm_seconds_sum)} / ${seconds(current.comparator_seconds_sum)}`));
  if(current.tasks) facts.append(fact("Trials per fit",`${num(current.arm_trials_mean)} / ${num(current.comparator_trials_mean)}`));
  if(isTime() && current.pooled_time_spread != null)
    facts.append(fact("Pooled time gap",`${pc(current.pooled_time_spread)} · ${current.pooled_time_within_2pct ? "within 2%" : "outside 2%"}`));
  if(primary(current)) facts.append(fact("Holm-adjusted p",pvalue(current.holm_p)));
}
function primaryTable() {
  headers($("primary-head"),[["Stacking control"],["Budget"],["Datasets","numeric"],
    ["Mean log loss improvement","numeric"],["95% interval","numeric"],["Holm-adjusted p","numeric"],["Superiority criteria"]]);
  const ordered=comparisons.filter(primary).sort((a,b) => Number(a.regime==="time")-Number(b.regime==="time") ||
    Number(a.comparator==="scaled")-Number(b.comparator==="scaled"));
  for(const row of ordered) {
    const criteria = row.superiority == null ? "–" : row.superiority ? "Met" : "Unmet";
    cells($("primary"),[[names[row.comparator]],[budget[row.regime]],[`${num(row.tasks)} / ${num(row.eligible_tasks)}`,"numeric"],
      [signed(row.mean_improvement),`numeric ${hue(row.mean_improvement)}`],
      [`${signed(row.mean_ci95_low)} to ${signed(row.mean_ci95_high)}`,"numeric"],[pvalue(row.holm_p),"numeric"],[criteria]]);
  }
}
function datasetTable() {
  const [arm,comparator]=$("contrast").value.split(":");
  const fields=[["Dataset"],["Measure"],[names[arm],"numeric"],[names[comparator],"numeric"],
    ["Improvement","numeric"],["Outcome"],["Fit time (first / second)","numeric"]];
  if(isTime()) fields.push(["Time match","numeric"]);
  headers($("dataset-head"),fields);
  const group=datasets.filter(row => samePair(row) && inScope(row) && (cohort()!=="matched" || row.matched_time));
  const query=$("find").value.trim().toLowerCase();
  const visible=group.filter(row => `${row.name} ${row.key}`.toLowerCase().includes(query));
  const ordinal=value => value === "−∞" ? -Number.MAX_VALUE : value === "∞" ? Number.MAX_VALUE : value ?? -Number.MAX_VALUE;
  const sort=$("sort").value;
  visible.sort((a,b) => (sort==="effect" ? ordinal(b.margin_units)-ordinal(a.margin_units) :
    sort==="time" ? (b.arm_seconds_sum || 0)-(a.arm_seconds_sum || 0) : 0) || a.name.localeCompare(b.name));
  $("datasets").replaceChildren();
  $("status").textContent=`${num(visible.length)} of ${num(group.length)} datasets shown · Select a dataset to inspect the paired seeds`;
  for(const row of visible) {
    const button=put("button",row.name,"link"); button.type="button"; button.addEventListener("click",()=>detail(row));
    const values=[[button,"dataset"],[metric[row.metric]],[num(row.arm_score),"numeric"],[num(row.comparator_score),"numeric"],
      [signed(row.signed_improvement),`numeric ${hue(row.signed_improvement)}`],
      [put("span",outcome(row.practical_sign),`pill ${hue(row.practical_sign)}`)],
      [`${seconds(row.arm_seconds_sum)} / ${seconds(row.comparator_seconds_sum)}`,"numeric"]];
    if(isTime()) values.push([timeStatus(row),"numeric"]);
    cells($("datasets"),values);
  }
  if(!visible.length) cells($("datasets"),[["No datasets match the selected filters.","empty"]]).firstChild.colSpan=fields.length;
}
function detail(record) {
  const dialog=$("detail"), box=put("div",null,"detail"), head=put("div",null,"detail-head");
  const title=put("h2",record.name); title.id="detail-title";
  const close=put("button","Close","close"); close.type="button"; close.addEventListener("click",()=>dialog.close());
  head.append(title,close); box.append(head);
  const task=data.tasks[record.key];
  if(task) {
    box.append(put("p",`${record.key} · ${metric[record.metric]} · ${num(Number(task.rows))} rows · ${num(Number(task.features))} features · ${task.classes} classes`,"muted"));
    if(task.notes) box.append(put("p",task.notes));
    if(task.source) {const link=put("a","Original data source"); link.href=task.source; box.append(link);}
  }
  if (record.metric === "log_loss") box.append(put("p",`Relative reduction in log loss · ${pc(record.relative_loss_improvement)}`));
  box.append(put("h3","Paired cases by seed"),put("p","Each seed combines both outer folds.","muted"));
  const scroll=put("div",null,"scroll"), table=put("table"), h=put("thead"), body=put("tbody");
  headers(h,[["Seed"],[names[record.arm],"numeric"],[names[record.comparator],"numeric"],
    ["Improvement","numeric"],["Outcome"],["Fit time (first / second)","numeric"]]);
  for(const row of seeds.filter(row=>samePair(row)&&row.key===record.key).sort((a,b)=>a.seed-b.seed)) {
    cells(body,[[String(row.seed)],[num(row.arm_score),"numeric"],[num(row.comparator_score),"numeric"],
      [signed(row.signed_improvement),"numeric"],[put("span",outcome(row.practical_sign),`pill ${hue(row.practical_sign)}`)],
      [`${seconds(row.arm_seconds_sum)} / ${seconds(row.comparator_seconds_sum)}`,"numeric"]]);
  }
  table.append(h,body); scroll.append(table); box.append(scroll);
  dialog.replaceChildren(box); dialog.showModal(); close.focus();
}
function render() {
  $("cohort-field").hidden=!isTime();
  overview(comparisons.find(row => samePair(row) && row.scope===$("scope").value && row.cohort===cohort()));
  datasetTable();
}
$("panel-size").textContent=num(Object.keys(data.tasks).length);
for(const id of ["contrast","scope","regime","cohort"]) $(id).addEventListener("change",render);
$("find").addEventListener("input",datasetTable); $("sort").addEventListener("change",datasetTable);
primaryTable(); render();
</script>
</body>
</html>
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=OUT)
    print(generate(parser.parse_args(argv).directory))


if __name__ == "__main__":
    main()
