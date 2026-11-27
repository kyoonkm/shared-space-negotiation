"""Build data/norms/cluster_types.html: an offline, self-contained page that is data/norms/cluster_types.csv
as a table, one row per cluster, for tagging type, theme and instructed.
Labels are automatic; nothing is pre-filled. Export writes cluster_types.csv back. Same conventions as data/hand_coding/coder.html: embedded data,
localStorage autosave in a try/catch, CSV export and import keyed by cluster id. No API calls.

  python analysis/descriptive/make_cluster_labeller.py
"""
import json

import pandas as pd

from rq_common import DESC, ROOT

OUT = ROOT / "data/norms/cluster_types.html"
TYPES = ["norm", "setting description", "other"]
THEMES = ["perceptual protection", "attention and activity protection", "quiet and other-regarding",
          "aggregation and fairness", "physical comfort", "not a norm"]
INSTRUCTED = ["yes", "no"]


def data():
    top = pd.read_csv(DESC / "D_top_clusters.csv").merge(
        pd.read_csv(DESC / "D_cluster_labels.csv")[["cluster", "auto_label", "top_object"]],
        on="cluster", how="left")
    pf = DESC / "D_cluster_prevalence.csv"
    prev = pd.read_csv(pf) if pf.exists() else pd.DataFrame(columns=["cluster"])
    ex = pd.read_csv(DESC / "D_cluster_examples.csv")
    meta = json.loads((DESC / "D_meta.json").read_text())
    out = []
    for _, r in top.sort_values("rank").iterrows():
        p = prev[prev.cluster == r.cluster] if len(prev) else prev
        out.append({
            "cluster": int(r.cluster), "rank": int(r["rank"]),
            "auto_label": r.auto_label, "top_object": r.top_object,
            "n_pair_occurrences": int(r.n_pair_occurrences),
            "n_unique_pairs": int(r.n_unique_pairs), "n_rationales": int(r.n_rationales),
            "top_pairs": [x.strip() for x in str(r.top_pairs).split(";") if x.strip()],
            "prevalence": [{"condition": x.condition, "model": x.model, "share": float(x.share),
                            "n_with_cluster": int(x.n_with_cluster), "n_scenarios": int(x.n_scenarios)}
                           for x in p.itertuples()],
            "examples": [{"rationale": x.rationale, "pairs": str(x.pairs_in_cluster)}
                         for x in ex[ex.cluster == r.cluster].itertuples()],
        })
    return out, meta


HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>cluster_types.csv</title>
<style>
  :root { --b: #dcdcd8; --bg: #fcfcfb; --bg2: #f4f4f1; --ink: #0b0b0b; --ink2: #52514e; --ac: #2a78d6; }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--ink);
         font: 14.5px/1.5 -apple-system, system-ui, sans-serif; }
  header { position: sticky; top: 0; z-index: 9; background: #fff; border-bottom: 1px solid var(--b);
           padding: 9px 16px; display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
  h1 { font-size: 15px; margin: 0 10px 0 0; }
  h1 span { color: var(--ink2); font-weight: 400; }
  button { font: inherit; padding: 5px 11px; border: 1px solid var(--b); background: #fff;
           border-radius: 5px; cursor: pointer; }
  button:hover { background: var(--bg2); }
  #status { margin-left: auto; font-size: 13px; color: var(--ink2); }
  .warn { color: #a40000; }
  main { padding: 14px 16px 90px; }
  table { border-collapse: collapse; width: 100%; }
  th, td { border: 1px solid var(--b); padding: 6px 8px; vertical-align: top; text-align: left; }
  th { background: var(--bg2); position: sticky; top: 43px; z-index: 5; font-size: 12.5px;
       text-transform: uppercase; letter-spacing: .04em; color: var(--ink2); }
  tr.done td { background: #f6fbf6; }
  .lab { font-weight: 650; font-size: 15px; }
  .pairs { color: var(--ink2); font-size: 12.5px; margin-top: 3px; }
  .meta { color: #8a8a85; font-size: 11.5px; margin-top: 3px; }
  select, input[type=text] { font: inherit; width: 100%; padding: 4px 5px; border: 1px solid var(--b);
                             border-radius: 4px; background: #fff; }
  select:invalid, select.empty { color: #9a9a95; }
  details { margin-top: 5px; }
  summary { cursor: pointer; color: var(--ac); font-size: 12.5px; }
  blockquote { margin: 6px 0 0; padding: 6px 10px; background: var(--bg2); border-left: 3px solid var(--b);
               font-size: 12.5px; color: var(--ink2); border-radius: 0 5px 5px 0; }
  col.c1 { width: 30%; } col.c2, col.c3, col.c4 { width: 15%; } col.c5 { width: 25%; }
</style></head>
<body>
<header>
  <h1>cluster_types.csv <span>&mdash; tag each cluster</span></h1>
  <button id="export">Export CSV</button>
  <button id="import">Import CSV</button>
  <input type="file" id="importFile" accept=".csv,text/csv" hidden>
  <span id="status"></span>
</header>
<main><table><colgroup><col class="c1"><col class="c2"><col class="c3"><col class="c4"><col class="c5"></colgroup>
<thead><tr><th>cluster</th><th>type</th><th>theme</th><th>instructed?</th><th>notes</th></tr></thead>
<tbody id="rows"></tbody></table></main>
<script>
const DATA = __DATA__, META = __META__;
const COLS = [["type", __TYPES__], ["theme", __THEMES__], ["instructed", __INSTRUCTED__]];
const KEY = "norm_cluster_types_v3";
let vals = {}, storageOk = true;

function esc(s) {
  return String(s == null ? "" : s).replace(/[&<>"]/g, c =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}
function load() {
  try { vals = JSON.parse(localStorage.getItem(KEY) || "{}"); }
  catch (e) { vals = {}; storageOk = false; }
}
function save() {
  try { localStorage.setItem(KEY, JSON.stringify(vals)); }
  catch (e) { storageOk = false; }
  let n = 0;
  DATA.forEach(c => {
    const v = vals[c.cluster] || {}, done = v.type && v.theme && v.instructed;
    if (done) n++;
    const tr = document.getElementById("r" + c.cluster);
    if (tr) tr.classList.toggle("done", !!done);
  });
  document.getElementById("status").innerHTML = storageOk
    ? n + " of " + DATA.length + " tagged &middot; autosaved"
    : "<span class='warn'>autosave unavailable &mdash; use Export CSV</span>";
}
function render() {
  document.getElementById("rows").innerHTML = DATA.map(c => {
    const v = vals[c.cluster] || {};
    const cells = COLS.map(([f, opts]) =>
      "<td><select data-f='" + f + "' data-c='" + c.cluster + "'>" +
      ["", ...opts].map(o => "<option value='" + esc(o) + "'" + (v[f] === o ? " selected" : "") + ">" +
        (o === "" ? "\u2014" : esc(o)) + "</option>").join("") + "</select></td>").join("");
    return "<tr id='r" + c.cluster + "'><td>" +
      "<div class='lab'>" + esc(c.auto_label) + "</div>" +
      "<div class='pairs'>" + esc(c.top_pairs.slice(0, 6).join("; ")) + "</div>" +
      "<div class='meta'>cluster " + c.cluster + " &middot; rank " + c.rank + " &middot; " +
      c.n_pair_occurrences.toLocaleString() + " pair occurrences &middot; object " + esc(c.top_object) +
      "</div>" +
      "<details><summary>" + c.examples.length + " example rationales</summary>" +
      c.examples.map(e => "<blockquote>" + esc(e.rationale) + "</blockquote>").join("") + "</details>" +
      "</td>" + cells +
      "<td><input type='text' data-f='notes' data-c='" + c.cluster + "' value='" + esc(v.notes || "") +
      "'></td></tr>";
  }).join("");
  document.querySelectorAll("[data-f]").forEach(el => {
    const ev = el.tagName === "SELECT" ? "change" : "input";
    el.addEventListener(ev, e => {
      const id = e.target.dataset.c;
      vals[id] = Object.assign({}, vals[id], { [e.target.dataset.f]: e.target.value });
      save();
    });
    if (el.tagName === "SELECT") el.classList.toggle("empty", !el.value);
  });
  save();
}
function csvCell(s) { return '"' + String(s == null ? "" : s).replace(/"/g, '""') + '"'; }
function exportCsv() {
  const head = ["cluster", "rank", "auto_label", "type", "theme", "instructed", "notes"];
  const rows = DATA.map(c => {
    const v = vals[c.cluster] || {};
    return [c.cluster, c.rank, c.auto_label, v.type || "", v.theme || "", v.instructed || "",
            v.notes || ""].map(csvCell).join(",");
  });
  const blob = new Blob([head.join(",") + "\n" + rows.join("\n") + "\n"], { type: "text/csv" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "cluster_types.csv";
  a.click();
  URL.revokeObjectURL(a.href);
}
function parseCsv(text) {
  const rows = []; let row = [], cell = "", q = false;
  for (let k = 0; k < text.length; k++) {
    const ch = text[k];
    if (q) {
      if (ch === '"' && text[k + 1] === '"') { cell += '"'; k++; }
      else if (ch === '"') q = false;
      else cell += ch;
    } else if (ch === '"') q = true;
    else if (ch === ",") { row.push(cell); cell = ""; }
    else if (ch === "\n") { row.push(cell); rows.push(row); row = []; cell = ""; }
    else if (ch !== "\r") cell += ch;
  }
  if (cell.length || row.length) { row.push(cell); rows.push(row); }
  return rows.filter(r => r.some(x => x !== ""));
}
function importCsv(text) {
  const rows = parseCsv(text);
  if (!rows.length) return;
  const head = rows[0].map(h => h.trim()), ix = n => head.indexOf(n);
  let n = 0;
  rows.slice(1).forEach(r => {
    const id = r[ix("cluster")];
    if (id === undefined || id === "") return;
    vals[Number(id)] = { type: ix("type") < 0 ? "" : r[ix("type")] || "",
                         theme: ix("theme") < 0 ? "" : r[ix("theme")] || "",
                         instructed: ix("instructed") < 0 ? "" : r[ix("instructed")] || "",
                         notes: ix("notes") < 0 ? "" : r[ix("notes")] || "" };
    n++;
  });
  render();
  document.getElementById("status").textContent = "imported " + n + " rows";
}
document.getElementById("export").onclick = exportCsv;
document.getElementById("import").onclick = () => document.getElementById("importFile").click();
document.getElementById("importFile").onchange = e => {
  const f = e.target.files[0];
  if (!f) return;
  const rd = new FileReader();
  rd.onload = () => importCsv(rd.result);
  rd.readAsText(f);
  e.target.value = "";
};
load();
render();
window.__test = { DATA, vals: () => vals, parseCsv, importCsv };
</script>
</body></html>
"""


def main():
    rows, meta = data()
    html = (HTML.replace("__DATA__", json.dumps(rows))
                .replace("__META__", json.dumps(meta))
                .replace("__TYPES__", json.dumps(TYPES))
                .replace("__THEMES__", json.dumps(THEMES))
                .replace("__INSTRUCTED__", json.dumps(INSTRUCTED)))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html, encoding="utf-8")
    print(f"wrote {OUT} ({len(html):,} bytes, {len(rows)} clusters)")


if __name__ == "__main__":
    main()
