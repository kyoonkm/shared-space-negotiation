# Whose Preferences Survive When LLM Agents Negotiate a Shared Space?

Code and data for a study of how LLM agents negotiate one configuration of a shared space, using a fully automated car cabin as the testbed. Four agents, each representing one occupant, negotiate one cabin setting; there is no correct answer, so outcomes are described by process and distribution (who concedes, whose preferences survive, how welfare is spread). The study varies the discussion prompt, the protocol, the model family, and the relationship between occupants.

The simulation pipeline follows the published prompts and description of Belz et al. (2026) and is reimplemented here from that description.

## Paper

[`paper/draft.pdf`](paper/draft.pdf) is the current draft, dated November 2026. It has not been peer reviewed and the numbers in it may change. An arXiv link will appear here once the preprint is online.

## Repository layout

| Folder | Content |
| --- | --- |
| `configs/` | Models, providers and request parameters (`models.toml`), conditions (`conditions.toml`), modality groups and effect separability (`decision_space.toml`) |
| `prompts/` | One plain-text file per role and variant; see `prompts/README.md` |
| `data/` | Activity sources and the derived activity pool; hand coding and norm-cluster labels; see `data/README.md` |
| `scenarios/` | The scenario sets used by every run, with proposer seat and speaking order |
| `src/` | Data building (`data/`), scenario sampling (`sampling/`), simulation pipeline and API client (`pipeline/`) |
| `analysis/judge/` | Condition-blind extraction of per-modality settings with Claude Haiku 5.5, and its validation (Cohen's kappa, test-retest) |
| `analysis/descriptive/` | RQ1-RQ4 measures, explanatory models, sample-size checks, norm clustering |
| `analysis/discussion_effects/` | Exploratory analyses E1-E3 |
| `analysis/outputs/`, `results/` | Tables, reports, and figures written by the analysis scripts (not in git; regenerate with the steps below) |
| `tests/` | Unit tests for data building, sampling, and the pipeline |
| `runs/` | Raw model outputs (not in git; released as a zip, see [Data release](#data-release)) |

## Setup

Python 3.12, environment managed with [uv](https://docs.astral.sh/uv/). `src/` uses the standard library only. `requirements.txt` lists the direct analysis and test dependencies; `requirements-lock.txt` pins the full environment every reported result was produced with. Use the lock file to reproduce the norm clusters exactly: BERTopic and UMAP results change with the versions of indirect dependencies such as torch and pynndescent.

```sh
uv venv --python 3.12.13
source .venv/bin/activate
uv pip install -r requirements-lock.txt
python -m pytest tests analysis/baselines/tests
```

API keys go in `.env` (never committed): `OPENROUTER_API_KEY` for the agent models, `ANTHROPIC_API_KEY` and `HAIKU_MODEL_ID` for the judge.

## Reproducing the results

Model outputs are not deterministic, so the released runs are the reference data. **To reproduce every table and figure without API calls, unzip the runs archive into `runs/` and start at step 5.** Steps 1-4 document how the data, runs, and judge outputs were produced.

**1. Activity pool** (no API calls; the Haiku judgments are already logged in `data/derived/`)

```sh
python src/data/finalize_kinetics.py
python src/data/merge_pool.py
```

**2. Scenarios** (fixed seeds; regenerated files are identical to the committed ones)

```sh
python src/sampling/sample_scenarios.py
python src/sampling/build_common.py     # needs runs/study1/C3/sonnet/scenarios.jsonl
python src/sampling/build_study2.py
```

**3. Simulation** (API calls, costs money; every call is logged append-only under `runs/<study>/<condition>/<model>/`)

```sh
python src/pipeline/run.py --condition C2 --model sonnet --dry-run    # print the plan and estimated cost
python src/pipeline/run.py --condition C2 --model sonnet
python src/pipeline/run.py --condition S2 --framing family --model sonnet
```

Conditions: C0, C1, C2, C2b, C3 (Study 1), C0s (single-agent with structured drafts, robustness) and S2 with `--framing family|carpool` (Study 2); models: `sonnet`, `luna`, `deepseek`. Execution mode (batch or regular) is set per condition in `configs/conditions.toml`.

**4. Judge extraction** (API calls; the outputs are in the runs archive under `runs/judge/`)

```sh
python analysis/judge/run_extraction.py                 # build requests, print counts and cost
python analysis/judge/run_extraction.py --submit --yes  # Anthropic Message Batches API
python analysis/judge/run_extraction.py --collect
```

**5. Analysis** (no API calls; reads only frozen runs and the judge outputs)

```sh
# descriptive summary (summary.md)
python analysis/descriptive/loader.py
python analysis/descriptive/c3_stopping.py
python analysis/descriptive/relationship_mentions.py
python analysis/descriptive/norm_clusters.py
python analysis/descriptive/summarize.py

python analysis/descriptive/norm_clusters_label.py

# research questions
python analysis/descriptive/rq1_opposition.py
python analysis/descriptive/rq2_aggregator.py
python analysis/descriptive/per_seat_share.py
python analysis/descriptive/rq3_concession.py
python analysis/descriptive/rq4_retention.py
python analysis/descriptive/rq_explanatory.py
python analysis/descriptive/rq_samplesize.py

# norms (RQ4); reads rq_explanatory.py outputs
python analysis/descriptive/norm_metrics.py             # uses the hand labels in data/norms/cluster_types.csv

# judge test-retest
python analysis/judge/retest.py

# exploratory E1-E3 and the Study 2 held-out check
python analysis/discussion_effects/e1_gain.py
python analysis/discussion_effects/e2_unique.py
python analysis/discussion_effects/e3_agreement.py
python analysis/discussion_effects/e3_advocacy.py
python analysis/discussion_effects/e3_budget.py
python analysis/discussion_effects/social_choice.py
python analysis/discussion_effects/s2_holdout.py
python analysis/discussion_effects/e3_lowest_groups.py   # reads e3_agreement.py and s2_holdout.py outputs
python analysis/discussion_effects/report.py

# non-LLM baselines and oracles (read the E1-E3 outputs above)
python analysis/baselines/run.py
python analysis/baselines/winner_change.py

# decision step: rerun only the aggregator on the stored Neutral requests (API calls, costs money),
# code the new final settings with the judge, then score them (paper, Appendix C.4)
python analysis/decision_step/rerun_aggregator.py --arm control --model sonnet   # arms: control, bestmin, shares
python analysis/decision_step/judge_finals.py --submit --yes
python analysis/decision_step/judge_finals.py --collect
python analysis/decision_step/analyze.py
```

Further checks and exploratory follow-ups, each run on its own after the steps above: `analysis/descriptive/{c3_checks,separability_strict,distress_counts}.py`, `analysis/judge/{blinding_cues,parse_report,leak_check}.py`, `analysis/discussion_effects/{e3_advocacy_sample,s2_draft_uptake,s2_draft_uptake_vocab,s2_lone_gap}.py`; `analysis/descriptive/results_report.py` collects the RQ1-RQ4 tables into one file.

Outputs are written to `analysis/outputs/` and `results/baselines/`. Bootstrap and clustering seeds are fixed in the scripts (`rq_common.py`, `norm_clusters.py`).

## Models

| Role | Request ID (OpenRouter) | Snapshot | Provider |
| --- | --- | --- | --- |
| Agent | `anthropic/claude-sonnet-5.5` | `claude-sonnet-5.5-20260928` | Anthropic |
| Agent | `openai/gpt-6-luna` | `gpt-6-luna-20260922` | OpenAI |
| Agent (open weights) | `deepseek/deepseek-v4.1-flash` | `deepseek-v4.1-flash-20260910` | DeepInfra, fp8 |
| Judge (native Anthropic API) | `claude-haiku-5-5` | alias; the API returned no dated snapshot. Runs: October 2026 | Anthropic |

All agent models are called through the same OpenAI-compatible client with identical prompts and `max_tokens`; the returned model and provider are checked on every response. Full parameters and the reasons for each are in `configs/models.toml`.

## Data and licenses

Scenarios use public label sets only (Drive&Act activity labels and filtered Kinetics-700 class names); sources, terms, and the derivation of each file are in `data/README.md`.

## Data release

The raw model outputs (every call record of Study 1, Study 2, the robustness baseline, and the judge) are attached as a zip to the GitHub release of this repository. Unzip it at the repository root so that the folders sit under `runs/`.

## License

Code: MIT (`LICENSE`). Derived data, prompts, and scenarios: CC BY 4.0, with the third-party terms listed in `LICENSE-DATA.md` (Drive&Act research-use terms; Kinetics-700 class names under Apache-2.0).
