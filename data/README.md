# Data

The activity pool is built from public label sets only. No video and no raw annotation file is used or redistributed.

| Source | What we use | File | Terms |
| --- | --- | --- | --- |
| Drive&Act (Martin et al., ICCV 2019) | Task-level (12) and mid-level (39) activity labels from the official `activities_3s` annotations, mapped by hand to 13 occupant activities | `derived/driveandact_activities.yaml` | Copyright Fraunhofer IOSB, research use only (https://www.driveandact.com/). The MIT license of github.com/Simael/zs-drive_and_act covers that zero-shot benchmark repository (splits and code), not the dataset annotations. Only label strings and chunk counts are kept; the annotation files are not part of this repository. |
| Kinetics-700 (Carreira et al., 2019) | The 700 action class names | `external/kinetics700_classes.txt`, copied from `tools/data/kinetics/label_map_k700.txt` in open-mmlab/mmaction2 (Apache-2.0) | Copied unchanged; the mmaction2 license is in `external/LICENSE-mmaction2.txt`. Cite the Kinetics-700 paper for the classes themselves. |

**Not used: ActivityNet Captions.** Its sentences describe YouTube scenes (mostly sports, outdoor, household), are often pronoun-dependent ("He then continues..."), and would have to be rewritten into short activity states, at which point they add little beyond a class-name list. It also has no explicit license for derived releases.

## Files

| File | Made by | Content |
| --- | --- | --- |
| `external/kinetics700_classes.txt` | copied | 700 Kinetics class names |
| `external/LICENSE-mmaction2.txt` | copied | Apache-2.0 license of mmaction2, the source of the class-name file |
| `derived/driveandact_activities.yaml` | hand | 13 Drive&Act activities with their source labels, plus the excluded labels and the rule |
| `derived/kinetics700_judgments.jsonl` | `src/data/filter_kinetics.py` | Haiku 5.5 judgment per label (append-only log with prompt hash and parameters). 702 lines: two labels (`dyeing eyebrows`, `playing marbles`) were judged twice after a retry; the last record is used |
| `derived/kinetics700_review.csv` | `filter_kinetics.py`, then hand | Review sheet: judge decision plus the hand columns `human_decision`, `human_phrase`, `human_protected`, `human_note` |
| `derived/kinetics700_filtered.json` | `src/data/finalize_kinetics.py` | 79 kept Kinetics activities |
| `derived/activity_pool.json` | `src/data/merge_pool.py` | 92 activities (13 Drive&Act, 79 Kinetics) |
| `hand_coding/sample_150.xlsx` | `analysis/judge/make_hand_sample.py` | 150 condition-blind turns for judge validation (50 each from C1, C2b, C3) |
| `hand_coding/sample_150_coding_*.csv` | hand | Hand codes used for Cohen's kappa |
| `norms/cluster_types.csv` | hand, via `analysis/descriptive/make_cluster_labeller.py` | Type and theme tag per norm cluster |

## Pipeline

1. **Drive&Act.** `derived/driveandact_activities.yaml` maps the official labels to 13 activities by hand. Driving control, takeover checks, entry/exit, doors, and seat belts are excluded (listed under `excluded:`).
2. **Kinetics-700 filter.** Haiku 5.5 judges every class name ("Can one occupant do this alone while seated in a moving car cabin?"), then **every passing label is reviewed by hand** (700 labels is small enough for a full review, so no precision sampling), and the hand decisions are cross-checked with Gemini 3. `src/data/filter_kinetics.py` writes the judgments and the review sheet; after the hand review, `src/data/finalize_kinetics.py` writes the kept labels (phrase, hand-set protected state). Of 242 yes/uncertain labels, 79 are kept (`human_decision`); drops include eating and drinking, instruments, multi-player games, alcohol, and near duplicates of Drive&Act or other Kinetics activities.
3. **Merge.** `src/data/merge_pool.py` combines both lists into `derived/activity_pool.json`. Each activity carries only a hand-set `protected_state` flag (`sitting_still` and `sleeping`). No resource or conflict tags: effect separability is a property of the cabin modality, not of the activity, and is fixed a priori per modality group in `configs/decision_space.toml`.
4. **Scenarios.** See below.

## Scenarios (`scenarios/`)

| File | Made by | Content |
| --- | --- | --- |
| `study1_scenarios.jsonl`, `.meta.json` | `src/sampling/sample_scenarios.py` (seed 20261019) | 500 scenarios and a flag for the 300-scenario subsample |
| `common_300.jsonl` | `src/sampling/build_common.py` | The 300-scenario subsample with the proposer seat and speaking order of the C3 Sonnet run (`runs/study1/C3/sonnet/scenarios.jsonl`); used by every Study 1 condition and model |
| `study2_150.jsonl` | `src/sampling/build_study2.py` (seed 20261022) | All 90 protected-state scenarios of `common_300` plus 60 without, records copied unchanged |

Sampling is simple random sampling of four distinct activities, one per seat, with one quota: 30% of scenarios contain exactly one occupant in a protected state (seat chosen at random), 70% contain none. Without the quota only 8.4% would (2 of 92 activities, 4 seats). Each record carries a `weight` that restores the unconditional share (0.2807 with a protected occupant, 1.3083 without; values in `study1_scenarios.meta.json`). Study 2 oversamples protected scenarios further, so population estimates on `study2_150` need weights recomputed for that subset.

## Reproducibility check

On 2026-10-30, every derived file above was regenerated from its inputs and compared with the committed file: `kinetics700_filtered.json`, `activity_pool.json`, `study1_scenarios.jsonl` and its meta file, `common_300.jsonl` (needs the C3 run logs), and `study2_150.jsonl` were all identical. The Haiku judgments themselves are not regenerated (model outputs); the logged judgments are the input.
