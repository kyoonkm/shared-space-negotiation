"""Build data/hand_coding/coder.html: a self-contained local tool for coding the 150-turn sample.
Rows come from sample_150.xlsx only (same blinded text, same order); the key file is never read.
The side panel shows the judge prompt's instructions verbatim (everything before OCCUPANTS:, with the
decision space filled in). The exported CSV has exactly the xlsx coding columns and value codes."""
import json
import sys
from pathlib import Path

from openpyxl import load_workbook

sys.path.insert(0, str(Path(__file__).resolve().parent))
from judge_inputs import GROUPS, PROMPT_PATH, ROOT, render_decision_space  # noqa: E402

XLSX = ROOT / "data/hand_coding/sample_150.xlsx"
HTML = ROOT / "data/hand_coding/coder.html"
TEXT_COLS = ["turn_id", "occupants", "discussion_so_far", "target_person", "target_text"]


def main():
    ws = load_workbook(XLSX)["coding"]
    rows = list(ws.iter_rows(values_only=True))
    header = list(rows[0])
    assert header[:5] == TEXT_COLS
    code_cols = header[5:]
    data = [dict(zip(TEXT_COLS, r[:5])) for r in rows[1:]]
    definitions = PROMPT_PATH.read_text(encoding="utf-8").split("OCCUPANTS:")[0].format(
        decision_space=render_decision_space()).rstrip()
    groups = [{"key": k, "label": g["label"], "states": g["states"]} for k, g in GROUPS.items()]
    expected = []
    for g in groups:
        expected += [f"{g['key']}__state", f"{g['key']}__per_seat", f"{g['key']}__detail_change"]
    expected += ["endorses_whole_current_proposal", "refers_to_protected_state", "notes"]
    assert code_cols == expected, code_cols
    payload = {"rows": data, "groups": groups, "columns": ["turn_id"] + code_cols, "definitions": definitions}
    html = TEMPLATE.replace("/*DATA*/null", json.dumps(payload, ensure_ascii=False).replace("</", "<\\/"))
    HTML.write_text(html, encoding="utf-8")
    print(f"wrote {HTML.relative_to(ROOT)} ({len(data)} turns, {len(code_cols)} coding columns)")


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Hand coding: 150 turns</title>
<style>
  body { font: 14px/1.45 -apple-system, system-ui, sans-serif; margin: 0; color: #1d1d1f; background: #f5f5f7; }
  header { display: flex; gap: 8px; align-items: center; padding: 8px 14px; background: #fff; border-bottom: 1px solid #ddd;
           position: sticky; top: 0; z-index: 2; flex-wrap: wrap; }
  header .grow { flex: 1; }
  button { font: inherit; padding: 4px 10px; border: 1px solid #bbb; border-radius: 6px; background: #fff; cursor: pointer; }
  button:hover { background: #eee; }
  #layout { display: grid; grid-template-columns: minmax(0, 1fr) 420px; gap: 14px; padding: 14px; }
  .card { background: #fff; border: 1px solid #ddd; border-radius: 8px; padding: 12px 14px; margin-bottom: 12px; }
  h2 { font-size: 13px; text-transform: uppercase; letter-spacing: .04em; color: #666; margin: 0 0 6px; }
  .occ div.protected { font-weight: 600; background: #fff4d6; border-left: 4px solid #e0a800; padding-left: 6px; }
  .disc p { margin: 0 0 8px; white-space: pre-wrap; }
  .target { background: #eaf3ff; border: 2px solid #2f6fd6; }
  .target .who { font-weight: 700; color: #2f6fd6; }
  .target .txt { white-space: pre-wrap; font-size: 15px; }
  table.form { border-collapse: collapse; width: 100%; }
  table.form td, table.form th { border-top: 1px solid #eee; padding: 6px 4px; vertical-align: top; text-align: left; }
  table.form th { font-weight: 600; width: 190px; }
  .seats { display: none; margin-top: 6px; gap: 6px; flex-wrap: wrap; }
  .seats.show { display: flex; }
  .seats label { background: #f1f1f4; border-radius: 6px; padding: 2px 6px; }
  label { margin-right: 10px; white-space: nowrap; }
  textarea { width: 100%; min-height: 50px; font: inherit; }
  #defs { position: sticky; top: 60px; max-height: calc(100vh - 80px); overflow: auto; white-space: pre-wrap;
          font: 12px/1.45 ui-monospace, Menlo, monospace; }
  .status { font-weight: 600; }
  .ok { color: #1a7f37; } .todo { color: #b35900; }
  #msg { color: #b00020; }
</style></head>
<body>
<header>
  <button id="prev">&larr; Previous</button>
  <button id="next">Next &rarr;</button>
  <button id="nextUncoded">Next uncoded</button>
  <span id="pos"></span>
  <span class="grow"></span>
  <span id="progress"></span>
  <button id="export">Export CSV</button>
  <button id="importBtn">Import CSV</button>
  <input type="file" id="importFile" accept=".csv,text/csv" hidden>
  <span id="msg"></span>
</header>
<div id="layout">
  <main>
    <div class="card"><h2>Occupants</h2><div class="occ" id="occ"></div></div>
    <div class="card"><details id="discBox" open><summary><h2 style="display:inline">Discussion so far</h2></summary>
      <div class="disc" id="disc"></div></details></div>
    <div class="card target"><h2>Target turn</h2><div class="who" id="who"></div><div class="txt" id="txt"></div></div>
    <div class="card"><h2>Coding <span class="status" id="status"></span></h2><form id="form"></form></div>
  </main>
  <aside><div class="card" id="defs"></div></aside>
</div>
<script>
const DATA = /*DATA*/null;
const KEY = "ssn_hand_coding_150_v1";
const rows = DATA.rows, groups = DATA.groups, columns = DATA.columns;
let store = {}, idx = 0, storageOk = true;

function load() {
  try { store = JSON.parse(localStorage.getItem(KEY) || "{}"); idx = +(localStorage.getItem(KEY + "_idx") || 0); }
  catch (e) { storageOk = false; store = {}; flash("Browser storage unavailable: use Export CSV to keep your work."); }
  if (!(idx >= 0 && idx < rows.length)) idx = 0;
}
function save() {
  try { localStorage.setItem(KEY, JSON.stringify(store)); localStorage.setItem(KEY + "_idx", String(idx)); }
  catch (e) { storageOk = false; flash("Could not save to browser storage: export a CSV now."); }
}
function flash(t) { document.getElementById("msg").textContent = t; }
function defaults() {
  const c = {};
  for (const g of groups) { c[g.key + "__state"] = "not_mentioned"; c[g.key + "__per_seat"] = ""; c[g.key + "__detail_change"] = "no"; }
  c.endorses_whole_current_proposal = ""; c.refers_to_protected_state = ""; c.notes = "";
  return c;
}
function codeOf(id) { return Object.assign(defaults(), store[id] || {}); }
function isCoded(id) {
  if (!store[id]) return false;
  const c = codeOf(id);
  if (!c.endorses_whole_current_proposal || !c.refers_to_protected_state) return false;
  return groups.every(g => c[g.key + "__state"] !== "per_seat" || c[g.key + "__per_seat"] !== "");
}
function parseSeats(s) {
  const m = {};
  (s || "").split(";").map(x => x.trim()).filter(Boolean).forEach(p => { const [k, v] = p.split("=").map(x => x.trim()); if (k) m[k] = v; });
  return m;
}
function esc(s) { return String(s ?? "").replace(/[&<>"]/g, ch => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[ch])); }
function radios(name, values, current) {
  return values.map(v => `<label><input type="radio" name="${name}" value="${v}" ${v === current ? "checked" : ""}> ${v}</label>`).join("");
}

function render() {
  const r = rows[idx], c = codeOf(r.turn_id);
  document.getElementById("occ").innerHTML = String(r.occupants).split("\n")
    .map(l => `<div class="${l.includes("(protected occupant)") ? "protected" : ""}">${esc(l)}</div>`).join("");
  document.getElementById("disc").innerHTML = String(r.discussion_so_far || "(none)").split("\n\n").map(p => `<p>${esc(p)}</p>`).join("");
  document.getElementById("who").textContent = r.target_person;
  document.getElementById("txt").textContent = r.target_text;
  let h = '<table class="form">';
  for (const g of groups) {
    const st = c[g.key + "__state"], seats = parseSeats(c[g.key + "__per_seat"]);
    const seatHtml = ["P1","P2","P3","P4"].map(s => `<label>${s} <select data-seat="${s}" data-group="${g.key}">
        <option value="">not mentioned</option>${g.states.map(v => `<option value="${v}" ${seats[s] === v ? "selected" : ""}>${v}</option>`).join("")}
      </select></label>`).join("");
    h += `<tr><th>${esc(g.label)}<br><small>${g.key}</small></th><td>
      <div>state: ${radios(g.key + "__state", [...g.states, "not_mentioned", "per_seat"], st)}</div>
      <div class="seats ${st === "per_seat" ? "show" : ""}" id="seats_${g.key}">${seatHtml}</div>
      <div>detail_change: ${radios(g.key + "__detail_change", ["yes", "no"], c[g.key + "__detail_change"])}</div></td></tr>`;
  }
  h += `<tr><th>endorses_whole_current_proposal</th><td>${radios("endorses_whole_current_proposal", ["yes","no"], c.endorses_whole_current_proposal)}</td></tr>`;
  h += `<tr><th>refers_to_protected_state</th><td>${radios("refers_to_protected_state", ["yes","no"], c.refers_to_protected_state)}</td></tr>`;
  h += `<tr><th>notes</th><td><textarea name="notes">${esc(c.notes)}</textarea></td></tr></table>`;
  document.getElementById("form").innerHTML = h;
  document.getElementById("pos").textContent = `Turn ${idx + 1} of ${rows.length} (${r.turn_id})`;
  updateStatus();
  save();
}
function updateStatus() {
  const id = rows[idx].turn_id, done = rows.filter(r => isCoded(r.turn_id)).length;
  const s = document.getElementById("status");
  s.textContent = isCoded(id) ? "coded" : "not yet coded";
  s.className = "status " + (isCoded(id) ? "ok" : "todo");
  document.getElementById("progress").textContent = `${done} / ${rows.length} coded`;
}
function readForm() {
  const id = rows[idx].turn_id, f = document.getElementById("form"), c = codeOf(id);
  for (const g of groups) {
    const st = f.querySelector(`input[name="${g.key}__state"]:checked`);
    c[g.key + "__state"] = st ? st.value : "not_mentioned";
    const dc = f.querySelector(`input[name="${g.key}__detail_change"]:checked`);
    c[g.key + "__detail_change"] = dc ? dc.value : "no";
    if (c[g.key + "__state"] === "per_seat") {
      c[g.key + "__per_seat"] = [...f.querySelectorAll(`select[data-group="${g.key}"]`)]
        .filter(s => s.value).map(s => `${s.dataset.seat}=${s.value}`).join("; ");
    } else c[g.key + "__per_seat"] = "";
    document.getElementById("seats_" + g.key).classList.toggle("show", c[g.key + "__state"] === "per_seat");
  }
  for (const k of ["endorses_whole_current_proposal", "refers_to_protected_state"]) {
    const v = f.querySelector(`input[name="${k}"]:checked`); c[k] = v ? v.value : "";
  }
  c.notes = f.querySelector('textarea[name="notes"]').value;
  store[id] = c; save(); updateStatus();
}
function go(i) { idx = Math.max(0, Math.min(rows.length - 1, i)); render(); window.scrollTo(0, 0); }

function csvCell(v) { v = String(v ?? ""); return /[",\n\r]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v; }
function exportCsv() {
  const lines = [columns.join(",")];
  for (const r of rows) {
    const c = store[r.turn_id] ? codeOf(r.turn_id) : {};
    lines.push(columns.map(k => csvCell(k === "turn_id" ? r.turn_id : c[k])).join(","));
  }
  const blob = new Blob([lines.join("\r\n") + "\r\n"], {type: "text/csv;charset=utf-8"});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "sample_150_coding_" + new Date().toISOString().slice(0, 16).replace(/[:T]/g, "-") + ".csv";
  document.body.appendChild(a); a.click(); a.remove();
  flash("");
}
function parseCsv(text) {
  const out = []; let row = [], cell = "", q = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (q) { if (ch === '"') { if (text[i + 1] === '"') { cell += '"'; i++; } else q = false; } else cell += ch; }
    else if (ch === '"') q = true;
    else if (ch === ",") { row.push(cell); cell = ""; }
    else if (ch === "\n" || ch === "\r") { if (ch === "\r" && text[i + 1] === "\n") i++; row.push(cell); out.push(row); row = []; cell = ""; }
    else cell += ch;
  }
  if (cell !== "" || row.length) { row.push(cell); out.push(row); }
  return out.filter(r => r.length > 1 || r[0] !== "");
}
function importCsv(text) {
  const t = parseCsv(text.replace(/^﻿/, ""));
  const head = t[0] || [];
  if (head.join(",") !== columns.join(",")) { flash("Import failed: the CSV columns do not match the coding columns."); return; }
  const ids = new Set(rows.map(r => r.turn_id)); let n = 0;
  for (const r of t.slice(1)) {
    const rec = Object.fromEntries(head.map((k, i) => [k, r[i] ?? ""]));
    if (!ids.has(rec.turn_id)) continue;
    const blank = head.slice(1).every(k => rec[k] === "");
    if (blank) continue;
    const c = defaults();
    for (const k of head.slice(1)) if (rec[k] !== "") c[k] = rec[k];
    store[rec.turn_id] = c; n++;
  }
  save(); render(); flash(`Imported ${n} coded rows.`);
}

document.getElementById("form").addEventListener("change", readForm);
document.getElementById("form").addEventListener("input", e => { if (e.target.name === "notes") readForm(); });
document.getElementById("prev").onclick = () => go(idx - 1);
document.getElementById("next").onclick = () => go(idx + 1);
document.getElementById("nextUncoded").onclick = () => {
  for (let k = 1; k <= rows.length; k++) { const j = (idx + k) % rows.length; if (!isCoded(rows[j].turn_id)) return go(j); }
  flash("All turns are coded.");
};
document.getElementById("export").onclick = exportCsv;
document.getElementById("importBtn").onclick = () => document.getElementById("importFile").click();
document.getElementById("importFile").onchange = e => {
  const f = e.target.files[0]; if (!f) return;
  const rd = new FileReader(); rd.onload = () => importCsv(rd.result); rd.readAsText(f); e.target.value = "";
};
document.getElementById("defs").textContent = "Coding definitions (verbatim from the judge prompt)\n\n" + DATA.definitions;
load(); render();
</script>
</body></html>
"""

if __name__ == "__main__":
    main()
