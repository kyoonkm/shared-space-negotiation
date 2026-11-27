"""Counts of the judge_parse rules per rule, condition, and model -> analysis/outputs/judge/parse_report.md.
Reads only the non-sealed full-run responses; the sealed 150 and the retest are reported when they are
opened after hand coding (same rules). Raw logs are not changed. No API calls."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judge_parse  # noqa: E402
from judge_inputs import ROOT  # noqa: E402

RUN = ROOT / "runs/judge" / (sys.argv[1] if len(sys.argv) > 1 else "extract_settings_v5")
OUT = ROOT / "analysis/outputs/judge/parse_report.md"


def main():
    meta = {}
    for line in open(RUN / "requests.jsonl", encoding="utf-8"):
        r = json.loads(line)
        meta[r["custom_id"]] = (r["condition"], r["model"], r["text_type"])
    out, rules = judge_parse.read(RUN / "responses.jsonl", RUN / "requests.jsonl", with_rules=True)
    rows = []
    for cid, applied in rules.items():
        cond, model, tt = meta[cid]
        for rule, groups in applied.items():
            for g in groups:
                rows.append({"condition": cond, "model": model, "text_type": tt, "rule": rule, "group": g, "custom_id": cid})
    hits = pd.DataFrame(rows, columns=["condition", "model", "text_type", "rule", "group", "custom_id"])
    texts = pd.DataFrame([(c, m) for c, m, _ in (meta[k] for k in out)], columns=["condition", "model"])
    n_texts = texts.groupby(["condition", "model"]).size().rename("texts")

    lines = ["# Judge output parse rules: counts", "",
             "Set: full run, non-sealed responses (`runs/judge/extract_settings/responses.jsonl`, "
             f"{len(out)} texts). The sealed 150 and the retest get the same rules and are counted when opened "
             "after hand coding. Raw logs are unchanged; rules are applied by `analysis/judge/judge_parse.py`.", "",
             "Rules: `detail_change_forced_no` (texts with no discussion), `others_expanded` (\"others=\" expanded "
             "to the unnamed seats), `per_seat_dropped` (single state kept, per_seat dropped), `group_missing` "
             "(state per_seat but per_seat empty or unparseable: group coded missing and excluded from analyses "
             "that need it). Counts are groups (one text can contribute several).", "",
             "## Totals", ""]
    tot = hits.groupby("rule").agg(groups=("group", "size"), texts=("custom_id", "nunique")).reindex(judge_parse.RULES, fill_value=0)
    lines += [tot.reset_index().to_markdown(index=False), "", "## Per condition and model (groups)", ""]
    per = hits.pivot_table(index=["condition", "model"], columns="rule", values="group", aggfunc="size", fill_value=0)
    per = per.reindex(columns=list(judge_parse.RULES), fill_value=0)
    per = pd.concat([n_texts, per], axis=1).fillna(0).astype(int)
    lines += [per.reset_index().to_markdown(index=False), "", "## group_missing and per_seat_dropped by modality group", ""]
    bg = hits[hits.rule.isin(["group_missing", "per_seat_dropped", "others_expanded"])].pivot_table(
        index="group", columns="rule", values="custom_id", aggfunc="size", fill_value=0)
    lines += [bg.reset_index().to_markdown(index=False) if len(bg) else "None.", ""]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
