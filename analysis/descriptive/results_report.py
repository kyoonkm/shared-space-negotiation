"""Write analysis/outputs/results.md: RQ1 (opposition) and RQ3 (concession), plus the Study 2
relationship-mention rate. No API calls.

  .venv/bin/python analysis/descriptive/results_report.py
"""
import re
import sys
from datetime import date
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT_DIR / "analysis/judge"))
import per_seat_share  # noqa: E402
import rq1_opposition  # noqa: E402
import rq2_aggregator  # noqa: E402
import rq3_concession  # noqa: E402
import rq4_retention  # noqa: E402
import rq_explanatory  # noqa: E402
import norm_clusters_label  # noqa: E402
import norm_metrics  # noqa: E402
import rq_samplesize  # noqa: E402
from mentions_section import section as mentions_section  # noqa: E402
import retest  # noqa: E402
from rq_common import COND_LABEL, COND_MAPPING_NOTE, N_BOOT, OUT, SEED  # noqa: E402

HEAD = [
    "# Results: RQ1-RQ4, explanatory models, sample size, judge test-retest", "",
    f"Generated {date.today().isoformat()} by `analysis/descriptive/results_report.py`.",
    "",
    f"Statistics: cluster bootstrap resampling scenarios, {N_BOOT} resamples, seed {SEED}; rates are a "
    "ratio of sums; every primary contrast is paired on the shared scenario set. Judge: v5 extraction, "
    "including the unsealed hand-coding turns, whose per-turn outputs are never printed.", "",
    COND_MAPPING_NOTE, "",
    "No interpretation is written in this file.", "",
]


CODE_RE = re.compile("|".join(rf"\b{re.escape(c)}\b" for c in
                              sorted(COND_LABEL, key=len, reverse=True)))


def displayed(line):
    """Condition code names -> display names, outside backticks. Code spans keep the
    code names, so file paths, custom_ids and model terms are untouched."""
    parts = line.split("`")
    for i in range(0, len(parts), 2):          # even indices are outside backticks
        parts[i] = CODE_RE.sub(lambda m: COND_LABEL[m.group(0)], parts[i])
    return "`".join(parts)


def main():
    lines = (HEAD + rq1_opposition.section() + per_seat_share.section()
             + ["", "---", ""] + rq2_aggregator.section() + per_seat_share.by_group()
             + ["", "---", ""] + rq3_concession.section() + mentions_section()
             + ["", "---", ""] + rq4_retention.section()
             + ["", "---", ""] + rq_explanatory.section()
             + ["", "---", ""] + rq_samplesize.section()
             + ["", "---", ""] + retest.section()
             + ["", "---", ""] + per_seat_share.appendix()
             + ["", "---", ""] + rq_explanatory.followups()
             + ["", "---", ""] + norm_clusters_label.section()
             + (["", "---", ""] + norm_metrics.section()
                if (ROOT_DIR / "data/norms/cluster_types.csv").exists() else []))
    lines = [displayed(x) for x in lines]
    (OUT / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT / 'results.md'} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
