"""Run one condition for one model (stdlib only).

    python src/pipeline/run.py --condition C2 --model sonnet --dry-run
    python src/pipeline/run.py --condition C1 --model luna --tag pilot --limit 20 --execution regular
    python src/pipeline/run.py --condition C2 --model deepseek              # batch, per conditions.toml
    python src/pipeline/run.py --condition S2 --framing family --model sonnet
    python src/pipeline/run.py --condition C0 --model sonnet
    python src/pipeline/run.py --condition C0s --model luna --tag pilot --pilot-sample   # robustness pilot

Writes append-only JSONL under runs/<study or tag>/<condition>[-<framing>]/<model>/:
  calls.jsonl      one record per API call (written when its scenario finishes)
  scenarios.jsonl  one summary per scenario (status ok or error)
  batches.jsonl, batch_results.jsonl   batch mode only (see batch_runner.py)
Rerunning skips scenarios that already have an ok summary; failed scenarios are run again.
"""

import argparse
import json
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

from batch_runner import BatchRunner
from client import BatchClient, FakeClient, ModelMismatch, OpenRouterClient
from config import (CONDITIONS_PATH, MODELS_PATH, ROOT, load_env, load_prompts, load_scenarios, load_toml,
                    relationship_line)
from protocol import ScenarioFailed, ScenarioRun, run_scenario

CONCURRENCY = 8
CONFIRM_ABOVE = 100


def done_hashes(path):
    done = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                s = json.loads(line)
                if s["status"] == "ok":
                    done.add(s["scenario_hash"])
    return done


def estimate(scenarios, condition, cond, prompts, meta, batch):
    """Run the real protocol on a fake client (C3 probes answer no: three full rounds)."""
    fake = FakeClient(meta["model_key"], meta["model_cfg"], meta["shared"], batch=batch)
    calls, usd = 0, 0.0
    for sc in scenarios:
        summary, _ = run_scenario(sc, condition, cond, prompts, fake, meta)
        calls += summary["n_calls"]
        usd += summary["cost_usd"]
    return calls, usd, fake


def pilot_sample(scenarios, crit):
    """Seeded pilot draw: min_protected scenarios with a protected occupant and the rest without one, i.e.
    the 30/70 quota of common_300 at n = 20. The same draw for every model."""
    rng = random.Random(crit["seed"])
    protected = [s for s in scenarios if s["protected_seat"]]
    other = [s for s in scenarios if not s["protected_seat"]]
    picked = rng.sample(protected, crit["min_protected"]) + rng.sample(other, crit["n_scenarios"] - crit["min_protected"])
    order = {s["scenario_hash"]: i for i, s in enumerate(scenarios)}
    return sorted(picked, key=lambda s: order[s["scenario_hash"]])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--condition", required=True, choices=["C0", "C0s", "C1", "C2", "C2b", "C3", "S2"])
    ap.add_argument("--model", required=True, choices=["sonnet", "luna", "deepseek"])
    ap.add_argument("--framing", default="none", help="Study 2 only: carpool or family")
    ap.add_argument("--limit", type=int, help="run only the first N scenarios of the condition's set")
    ap.add_argument("--scenario", help="run only this scenario hash")
    ap.add_argument("--rerun", action="store_true",
                    help="with --scenario: run it again even if it has an ok summary (appended; the latest record wins)")
    ap.add_argument("--tag", help="write under runs/<tag>/ (e.g. pilot, smoke) instead of runs/<study>/")
    ap.add_argument("--execution", choices=["regular", "batch"], help="override the condition's execution mode")
    ap.add_argument("--pilot-sample", action="store_true",
                    help="robustness conditions: the seeded pilot draw from [pilot.robustness] in conditions.toml")
    ap.add_argument("--dry-run", action="store_true", help="estimate calls and cost, print 3 requests; no API calls")
    args = ap.parse_args(argv)

    models = load_toml(MODELS_PATH)
    conditions = load_toml(CONDITIONS_PATH)
    shared = models["shared_params"]
    model_cfg = models["agents"][args.model]
    if args.condition == "S2":
        study, cond = "study2", conditions["study2"]["conditions"]["S2"]
        if args.framing not in conditions["study2"]["framings"]:
            sys.exit(f"error: Study 2 needs --framing {conditions['study2']['framings']}")
        folder_name = f"S2-{args.framing}"
    elif args.condition in conditions["robustness"]["conditions"]:
        study, cond = "robustness", conditions["robustness"]["conditions"][args.condition]
        if args.framing != "none":
            sys.exit("error: --framing is for Study 2 (S2) only")
        folder_name = args.condition
    else:
        study, cond = "study1", conditions["study1"]["conditions"][args.condition]
        if args.framing != "none":
            sys.exit("error: --framing is for Study 2 (S2) only")
        folder_name = args.condition
    allowed = cond.get("models", conditions[study]["models"])
    if args.model not in allowed:
        sys.exit(f"error: {args.condition} runs only {allowed}")
    execution = args.execution or cond["execution"]
    prompts = load_prompts(cond)
    study = args.tag or study
    meta = {"study": study, "model_key": args.model, "model_cfg": model_cfg, "shared": shared,
            "framing": args.framing, "relationship_line": relationship_line(args.framing), "execution": execution}

    scenarios = load_scenarios(cond["scenarios"], cond.get("subsample_only", False))
    if args.scenario:
        scenarios = [s for s in scenarios if s["scenario_hash"] == args.scenario]
        if not scenarios:
            sys.exit(f"error: scenario {args.scenario} is not in this condition's set")
    if args.pilot_sample:
        if args.condition not in conditions["robustness"]["conditions"]:
            sys.exit("error: --pilot-sample is for robustness conditions only")
        scenarios = pilot_sample(scenarios, conditions["pilot"]["robustness"])
    if args.limit:
        scenarios = scenarios[: args.limit]
    folder = ROOT / "runs" / study / folder_name / args.model
    done = done_hashes(folder / "scenarios.jsonl")
    if args.rerun:
        if not args.scenario:
            sys.exit("error: --rerun needs --scenario")
        done.discard(args.scenario)
    todo = [s for s in scenarios if s["scenario_hash"] not in done]

    calls, usd, fake = estimate(todo, args.condition, cond, prompts, meta, execution == "batch")
    model_name = model_cfg["batch_model_id"] if execution == "batch" else model_cfg["model_id"]
    print(f"{folder_name} / {args.model} ({model_name} via {model_cfg['provider']}, {execution}) -> {folder.relative_to(ROOT)}")
    print(f"scenarios: {len(scenarios)} selected, {len(scenarios) - len(todo)} done, {len(todo)} to run")
    print(f"calls: up to {calls}; rough cost estimate without caching: ${usd:.2f} "
          f"(fake responses, ~4 chars/token{', batch price' if execution == 'batch' else ''})")

    if args.dry_run:
        for body in fake.bodies[:3]:
            print("\nrequest body\n" + json.dumps(body, indent=2, ensure_ascii=False))
        return
    if not todo:
        print("nothing to do")
        return
    if calls > CONFIRM_ABOVE:
        try:
            answer = input(f"Run up to {calls} calls for about ${usd:.2f}? [y/N] ")
        except EOFError:
            answer = ""
        if answer.strip().lower() != "y":
            sys.exit("aborted")

    api_key = load_env().get(models["api"]["key_env"], "").strip()
    if not api_key:
        sys.exit(f"error: {models['api']['key_env']} is not set in .env")

    folder.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    totals = {"ok": 0, "error": 0, "cost": 0.0}

    def write(records, summary):
        with lock:
            with (folder / "calls.jsonl").open("a", encoding="utf-8") as f:
                for r in records:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            with (folder / "scenarios.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(summary, ensure_ascii=False) + "\n")
            totals[summary["status"]] += 1
            totals["cost"] += summary.get("cost_usd") or 0
            n = totals["ok"] + totals["error"]
            if summary["status"] == "error":
                print(f"error in {summary['scenario_hash']}: {summary['error']}", flush=True)
            if n % 10 == 0 or n == len(todo):
                print(f"{n}/{len(todo)} scenarios ({totals['error']} errors), cost so far ${totals['cost']:.3f}", flush=True)

    try:
        if execution == "batch":
            client = BatchClient(args.model, model_cfg, shared, api_key, models["api"]["base_url"],
                                 log=lambda m: print(m, flush=True))
            runs = [ScenarioRun(sc, args.condition, cond, prompts, meta) for sc in todo]
            BatchRunner(client, folder, write, log=lambda m: print(m, flush=True)).run(runs)
        else:
            client = OpenRouterClient(args.model, model_cfg, shared, api_key, models["api"]["base_url"])

            def work(sc):
                try:
                    summary, records = run_scenario(sc, args.condition, cond, prompts, client, meta)
                except ScenarioFailed as e:
                    records = e.records
                    summary = {"run_id": records[0]["run_id"] if records else None, "scenario_hash": sc["scenario_hash"],
                               "study": study, "condition": args.condition, "model_key": args.model,
                               "framing": args.framing, "execution": execution, "status": "error", "error": str(e),
                               "n_calls": len(records), "cost_usd": round(sum(r["cost_usd"] or 0 for r in records), 6)}
                write(records, summary)

            with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
                for fut in as_completed([pool.submit(work, sc) for sc in todo]):
                    fut.result()
    except ModelMismatch as e:
        sys.exit(f"ABORTED: model or provider mismatch: {e}")
    print(f"done: {totals['ok']} ok, {totals['error']} errors, cost ${totals['cost']:.3f}", flush=True)


if __name__ == "__main__":
    main()
