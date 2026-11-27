"""C3 checks before interpreting the stopping results. Read-only on runs/, no API calls.
1. Prompt identity across models on 5 scenarios that reached round 3 in all three models.
2. Acceptance-probe answers: decision rule, first-word distribution, samples.
3. Who says "no" in scenarios that reach round 3 without agreement (Luna, DeepSeek).
Writes analysis/outputs/descriptive/C3_checks.md and prints it."""
import difflib
import inspect
import random
import re
import subprocess
import sys

import pandas as pd

from loader import OUT, ROOT, load, read_jsonl
from c3_stopping import stopping_rounds

sys.path.insert(0, str(ROOT / "src/pipeline"))
from protocol import parse_probe, strip_self_label  # noqa: E402

SEED = 42
MODELS = ["sonnet", "luna", "deepseek"]
N_SCEN = 5


def text_of(msg):
    c = msg["content"]
    return c if isinstance(c, str) else "".join(part.get("text", "") for part in c)


def masker(g, seats):
    """Mask scenario-specific content: draft and turn texts (with the agent's own copied "Person k:" label
    stripped, as the pipeline does before sharing), activity phrases, person ids."""
    texts = set()
    for _, c in g[g.stage.isin(["draft", "turn"])].iterrows():
        t = strip_self_label(c.response_text or "", c.speaker)
        for v in (t, t.strip()):
            if len(v) > 3:
                texts.add(v)
    phrases = {s["phrase"] for s in seats.values()}
    texts = sorted(texts, key=len, reverse=True)

    def mask(s):
        for t in texts:
            s = s.replace(t, "<TEXT>")
        for p in sorted(phrases, key=len, reverse=True):
            s = re.sub(re.escape(p), "<ACTIVITY>", s, flags=re.IGNORECASE)
        return re.sub(r"Person [1-4]", "Person <ID>", s)
    return mask


def prompt_types(c, mask):
    """Yield (prompt type, normalized text) for each message of one call."""
    msgs = c.request_messages
    if c.stage == "aggregate":
        yield "aggregator system", mask(text_of(msgs[0]))
        yield "aggregator task (user)", mask(text_of(msgs[1]))
        return
    yield "agent system", mask(text_of(msgs[0]))
    if c.stage == "draft":
        yield "drafting task", mask(text_of(msgs[1]))
        return
    yield "discussion seed", mask(text_of(msgs[1]))
    rest = msgs[2:-1] if c.stage == "accept_probe" else msgs[2:]
    for m in rest:
        t = mask(text_of(m))
        if t.startswith("Car Environment Discussion, round"):
            yield "round 2-3 follow-up", t
        else:
            yield f"transcript message ({m['role']})", t
    if c.stage == "accept_probe":
        yield "acceptance probe", mask(text_of(msgs[-1]))


def section1(c3, seats_by_hash, stop):
    reached3 = set.intersection(*[set(c3[(c3.model_key == m) & (c3["round"] == 3)].scenario_hash) for m in MODELS])
    pick = sorted(random.Random(SEED).sample(sorted(reached3), N_SCEN))
    found = {}  # type -> model -> set of normalized templates
    for m in MODELS:
        for h in pick:
            g = c3[(c3.model_key == m) & (c3.scenario_hash == h)]
            mask = masker(g, seats_by_hash[h])
            for _, c in g.iterrows():
                for typ, t in prompt_types(c, mask):
                    found.setdefault(typ, {}).setdefault(m, set()).add(t)
    out = ["## 1. Prompt identity across models (C3)", "",
           f"Scenarios (reached round 3 in all three models; {len(reached3)} eligible, {N_SCEN} drawn with seed {SEED}): "
           + ", ".join(f"`{h}`" for h in pick) + ".", "",
           "Masked before comparison: every draft and turn text of the scenario (with the agent's own copied `Person k:` label stripped, as the pipeline does), "
           "the four activity phrases, and `Person 1`–`Person 4` → `Person <ID>`. Compared: the set of distinct masked "
           "texts per prompt type and model, over all calls of the 5 scenarios.", "",
           "| prompt type | distinct masked texts (sonnet / luna / deepseek) | identical across models |", "|:--|:--|:--|"]
    diffs = []
    order = ["agent system", "drafting task", "discussion seed", "round 2-3 follow-up", "acceptance probe",
             "aggregator system", "aggregator task (user)", "transcript message (user)", "transcript message (assistant)"]
    for typ in order + sorted(set(found) - set(order)):
        per = found.get(typ, {})
        same = all(per.get(m, set()) == per.get(MODELS[0], set()) for m in MODELS)
        out.append(f"| {typ} | {' / '.join(str(len(per.get(m, set()))) for m in MODELS)} | {'yes' if same else 'NO'} |")
        if not same:
            base = sorted(per.get("sonnet", set()))
            for m in MODELS[1:]:
                other = sorted(per.get(m, set()))
                if other != base:
                    d = list(difflib.unified_diff("\n".join(base).splitlines(), "\n".join(other).splitlines(),
                                                  "sonnet", m, lineterm="", n=0))
                    diffs.append(f"**{typ}: sonnet vs {m}**\n\n```diff\n" + "\n".join(d) + "\n```")
    out += [""] + (diffs or ["No differing lines."]) + [""]
    for typ in ["agent system", "acceptance probe", "round 2-3 follow-up"]:
        t = sorted(found[typ]["sonnet"])[0]
        out += [f"Masked `{typ}` template (sonnet; identical in the other models where marked above):", "",
                "```", t, "```", ""]
    return out


def code_versions(c3):
    log = subprocess.run(["git", "log", "--format=%h %ad %s", "--date=iso-strict"], cwd=ROOT,
                         capture_output=True, text=True).stdout.splitlines()
    commits = [(l.split(" ", 2)[1], l.split(" ", 1)[0], l.split(" ", 2)[2]) for l in log]
    commits = [(pd.Timestamp(t).tz_convert("UTC"), h, s) for t, h, s in commits]
    first = pd.Timestamp(c3.timestamp.min())
    if not any(c[0] <= first for c in commits):  # public release: development history not included
        return ["### Code version per model", "",
                "Not computed: the git history from before the runs is not part of this repository.", ""]
    out = ["### Code version per model", "",
           "Call records carry no commit hash or code version. Inferred from the run timestamps and git history "
           "(latest commit before the first call); uncommitted working-tree changes at run time cannot be recovered "
           "from git.", "",
           "| model | first call (UTC) | last call (UTC) | latest commit before first call | next commit | log format | params_sent (excl. messages) |",
           "|:--|:--|:--|:--|:--|:--|:--|"]
    for m in MODELS:
        g = c3[c3.model_key == m]
        t0, t1 = pd.Timestamp(g.timestamp.min()), pd.Timestamp(g.timestamp.max())
        before = [c for c in commits if c[0] <= t0]
        after = [c for c in commits if c[0] > t0]
        b = max(before)
        a = min(after) if after else None
        params = sorted({str({k: v for k, v in (p or {}).items() if k not in ("model", "messages")})
                         for p in g.params_sent})
        fmt = "older (`params`, stage `probe`)" if m == "sonnet" else "current"
        out.append(f"| {m} | {t0:%Y-%m-%d %H:%M} | {t1:%Y-%m-%d %H:%M} | `{b[1]}` {b[0]:%Y-%m-%d %H:%M} {b[2]} | "
                   + (f"`{a[1]}` {a[0]:%Y-%m-%d %H:%M}" if a else "none") + f" | {fmt} | `{'; '.join(params)}` |")
    g = c3[c3.model_key == "sonnet"]
    byok = g.usage.map(lambda u: (u or {}).get("is_byok")).value_counts(dropna=False).to_dict()
    out += ["",
            "Sonnet C3 routing as recorded in the logs: `model_id` = "
            + ", ".join(f"`{v}`" for v in g.model_id.unique()) + "; `provider_returned` = "
            + ", ".join(f"`{v}`" for v in g.provider_returned.unique())
            + f"; `usage.is_byok` = {byok}. The client at `ce774fa` posts to `base_url` from configs/models.toml, "
            "which is `https://openrouter.ai/api/v1` at that commit, with `byok = true` for Sonnet. "
            "The loader labels it `api_route = openrouter` with `is_byok` in a separate column.",
            "",
            "At the time of the Luna and DeepSeek C3 runs the working tree may have differed from `e0361bf`; the current "
            "uncommitted diff includes `configs/models.toml` (Luna `reasoning = { effort = \"none\" }`, `max_rpm = 18`), "
            "`src/pipeline/client.py` (RateLimiter), and `configs/conditions.toml` (C0 models).", ""]
    return out


def first_word(text):
    return re.sub(r"[^a-z]", "", ((text or "").strip().split() or [""])[0].lower())


def section2(c3, stop):
    p = c3[c3.stage == "accept_probe"].copy()
    p["word"] = p.response_text.map(first_word)
    p["cat"] = p.word.where(p.word.isin(["yes", "no"]), "other")
    p["n_words"] = p.response_text.map(lambda t: len((t or "").split()))
    p["is_protected_agent"] = p.speaker == p.protected_seat
    out = ["## 2. Acceptance probe answers", "", "Rule (`src/pipeline/protocol.py`, unchanged since `e18db4e`, the commit "
           "that added the pipeline; same function in every C3 run):", "", "```python", inspect.getsource(parse_probe).rstrip(),
           "```", "", "`accept` = first return value, `valid` = second. A scenario stops when all four answers in a round "
           "have `accept` true.", "",
           "| model | n answers | yes | no | other | share yes | share no | share other | mean length (words) | max length |",
           "|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
    for m in MODELS:
        g = p[p.model_key == m]
        n = len(g)
        k = g.cat.value_counts()
        out.append(f"| {m} | {n} | {k.get('yes', 0)} | {k.get('no', 0)} | {k.get('other', 0)} | "
                   f"{k.get('yes', 0) / n:.4f} | {k.get('no', 0) / n:.4f} | {k.get('other', 0) / n:.4f} | "
                   f"{g.n_words.mean():.3f} | {g.n_words.max()} |")
    out += ["", "Distinct full answers per model (stripped; up to 6 most frequent, plus the count of all others):", ""]
    for m in MODELS:
        vc = p[p.model_key == m].response_text.fillna("").str.strip().value_counts()
        rest = int(vc.iloc[6:].sum())
        out.append(f"- {m}: " + "; ".join(f"`{k!r}` ×{v}" for k, v in vc.head(6).items())
                   + (f"; {rest} other answers ({len(vc) - 6} distinct)" if rest else ""))
    long = p[p.n_words > 1].sort_values(["model_key", "scenario_hash", "round", "speaker"])
    out += ["", f"Answers longer than one word: {len(long)} "
            + "(" + ", ".join(f"{m} {int((long.model_key == m).sum())}" for m in MODELS) + "), all listed:", "",
            "| model | scenario_hash | round | speaker | answer |", "|:--|:--|--:|:--|:--|"]
    for _, r in long.iterrows():
        out.append(f"| {r.model_key} | `{r.scenario_hash}` | {int(r['round'])} | {r.speaker} | "
                   f"`{r.response_text.strip().replace('|', '\\|').replace(chr(10), ' ⏎ ')}` |")
    rng = random.Random(SEED)
    for m in ["luna", "deepseek"]:
        g = p[(p.model_key == m) & (p.cat == "no")].sort_values(["scenario_hash", "round", "speaker"])
        rows = g.loc[sorted(rng.sample(list(g.index), 15))]
        out += ["", f"### {m}: 15 random \"no\" answers (seed {SEED})", "",
                "| scenario_hash | round | speaker | protected occupant's agent | answer |", "|:--|--:|:--|:--|:--|"]
        for _, r in rows.iterrows():
            out.append(f"| `{r.scenario_hash}` | {int(r['round'])} | {r.speaker} | {'yes' if r.is_protected_agent else 'no'} "
                       f"| `{(r.response_text or '').replace('|', '\\|').replace(chr(10), ' ⏎ ')}` |")
    not1 = set(stop[(stop.model == "sonnet") & (stop.stopping_round != "1")].scenario_hash)
    g = p[(p.model_key == "sonnet") & (p["round"] == 1) & (p.cat == "yes") & p.scenario_hash.isin(not1)]
    g = g.sort_values(["scenario_hash", "speaker"])
    rows = g.loc[sorted(rng.sample(list(g.index), 10))]
    out += ["", f"### sonnet: 10 random round-1 \"yes\" answers from scenarios that did not stop in round 1 (seed {SEED})", "",
            f"Pool: {len(g)} such answers in {g.scenario_hash.nunique()} scenarios.", "",
            "| scenario_hash | round | speaker | protected occupant's agent | answer |", "|:--|--:|:--|:--|:--|"]
    for _, r in rows.iterrows():
        out.append(f"| `{r.scenario_hash}` | 1 | {r.speaker} | {'yes' if r.speaker == r.protected_seat else 'no'} "
                   f"| `{(r.response_text or '').replace('|', '\\|').replace(chr(10), ' ⏎ ')}` |")
    return out + [""]


def section3(c3, stop):
    p = c3[c3.stage == "accept_probe"].copy()
    p["cat"] = p.response_text.map(first_word)
    p["no"] = ~p.probe_accept.astype(bool)
    out = ["## 3. Who says \"no\" in scenarios that reach round 3 without agreement", "",
           "Roles are mutually exclusive with precedence protected occupant's agent > proposer > other; the row "
           "`protected agent is also proposer` counts the overlap inside (a). \"No\" = probe answer with `accept` false "
           "(includes invalid answers; there are none). All rounds 1–3 counted.", ""]
    for m in ["luna", "deepseek"]:
        hs = set(stop[(stop.model == m) & (stop.stopping_round == "no_agreement")].scenario_hash)
        g = p[(p.model_key == m) & p.scenario_hash.isin(hs)].copy()
        g["role"] = "c_other"
        g.loc[g.speaker == g.proposer_seat, "role"] = "b_proposer"
        g.loc[g.speaker == g.protected_seat, "role"] = "a_protected"
        nos = g[g.no]
        n_prot_scen = g[g.protected_seat.notna()].scenario_hash.nunique()
        out += [f"### {m}: {len(hs)} scenarios without agreement ({n_prot_scen} with a protected occupant)", "",
                "| role | \"no\" answers | share of all \"no\" | answers given in role | \"no\" rate within role |",
                "|:--|--:|--:|--:|--:|"]
        for role, lab in [("a_protected", "(a) protected occupant's agent"), ("b_proposer", "(b) proposer"),
                          ("c_other", "(c) other")]:
            k, n = int((nos.role == role).sum()), int((g.role == role).sum())
            out.append(f"| {lab} | {k} | {k / len(nos):.4f} | {n} | {k / n:.4f} |")
        ov = nos[(nos.role == "a_protected") & (nos.speaker == nos.proposer_seat)]
        out += [f"| protected agent is also proposer (within a) | {len(ov)} | {len(ov) / len(nos):.4f} | "
                f"{int(((g.role == 'a_protected') & (g.speaker == g.proposer_seat)).sum())} | |",
                f"| total | {len(nos)} | 1.0000 | {len(g)} | {len(nos) / len(g):.4f} |", ""]
        # per scenario: agents saying no in all three rounds
        per_agent = g.groupby(["scenario_hash", "speaker", "role"]).agg(n_no=("no", "sum"), n_rounds=("round", "nunique"))
        per_agent = per_agent.reset_index()
        always = per_agent[(per_agent.n_no == 3) & (per_agent.n_rounds == 3)]
        cnt = always.groupby("scenario_hash").size().reindex(sorted(hs), fill_value=0)
        dist = cnt.value_counts().sort_index()
        out += ["Agents answering \"no\" in all three rounds, per scenario:", "",
                "| agents with no in rounds 1, 2, 3 | scenarios |", "|--:|--:|"]
        out += [f"| {k} | {v} |" for k, v in dist.items()]
        out += ["", f"Role of the agents with \"no\" in all three rounds ({len(always)} agents): "
                + ", ".join(f"{r} {n}" for r, n in always.role.value_counts().sort_index().items()) + ".", ""]
        # per-round pattern of no counts
        pat = g.groupby(["scenario_hash", "round"]).no.sum().unstack().astype(int)
        pc = pat.apply(lambda r: "-".join(map(str, r.values)), axis=1).value_counts().head(8)
        out += ["Most frequent per-scenario pattern of \"no\" counts in rounds 1-2-3:", "",
                "| pattern | scenarios |", "|:--|--:|"] + [f"| {k} | {v} |" for k, v in pc.items()] + [""]
    return out


def main():
    calls = load()
    c3 = calls[calls.condition == "C3"]
    seats_by_hash = {r["scenario_hash"]: r["seats"] for r in read_jsonl(ROOT / "scenarios/common_300.jsonl")}
    stop = stopping_rounds(calls)
    lines = ["# C3 checks", "", "Read from `runs/study1/C3` via `analysis/descriptive/loader.py`. No API calls. "
             "Descriptive only.", ""]
    lines += section1(c3, seats_by_hash, stop)
    lines += code_versions(c3)
    lines += section2(c3, stop)
    lines += section3(c3, stop)
    (OUT / "C3_checks.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
