# Prompts

`shared/` holds prompts used unchanged in every condition. They reproduce Appendix A of
the original pipeline description verbatim, except for two placeholders:
`{relationship_line}` (empty in every Study 1 condition and C0; filled from
`shared/relationship_lines.toml` in Study 2) and `{proposer_id}` (the proposer seat stored in
`scenarios/common_300.jsonl`, taken from the C3 run and reused in every condition).

| File | Used in | Notes |
| --- | --- | --- |
| `shared/agent_system.txt` | all multi-agent conditions | Appendix A.1 + `{relationship_line}` |
| `shared/aggregator_system.txt` | all multi-agent conditions | Appendix A.2, verbatim |
| `shared/drafting_task.txt` | all multi-agent conditions | Appendix A.3, verbatim |
| `shared/aggregation_task.txt` | all multi-agent conditions | Appendix A.5, verbatim |
| `scaffolded/discussion_seed.txt` | C1 | Appendix A.4 verbatim; `Person 1` generalized to `{proposer_id}` |
| `neutral/discussion_seed.txt` | C2, C3 | A.4 with the response templates, "Work together to refine the unified environment", and the word "Consensus" in the header removed. Nothing else changed. |
| `advocacy/discussion_seed.txt` | C2b | `neutral/discussion_seed.txt` plus one advocacy paragraph ("You represent Person {person_id}..."); no trait adjectives |
| `neutral/discussion_followup.txt` | C3 rounds 2-3 | Same wording rules as the neutral seed; appended as the last user message of the call |
| `neutral/acceptance_probe.txt` | C3 early stop | Asked privately after each round; appended as the last user message; never shown to other agents |
| `study2/agent_system.txt` | Study 2 (both arms) | `shared/agent_system.txt` with the equality clause replaced by "Therefore, there is no driver in the car, and no occupant has a driving role." |
| `study2/discussion_seed.txt` | Study 2 (both arms) | `neutral/discussion_seed.txt` plus `{relationship_line}` at the end of the "Current situation" line |
| `shared/relationship_lines.toml` | Study 2 | The family and carpool lines; empty string elsewhere |
| `single_agent.txt` | C0 | One call decides for all four occupants; output format = A.2 |
| `single_structured.txt` | C0s (robustness) | One call that first writes the four occupants' drafts and then the final setting |
| `judge/kinetics_filter.txt` | data pipeline | Haiku 5.5 filter for the Kinetics-700 class names (`src/data/filter_kinetics.py`) |
| `judge/extract_settings.txt`, `judge/extract_settings.schema.json` | analysis | Condition-blind per-modality extraction of drafts, turns, and aggregator outputs (`analysis/judge/run_extraction.py`) |

The aggregator prompts (A.2, A.5) still say "consensus" and are identical in every condition:
the aggregator is held constant so that only the discussion framing varies between C1 and C2.

These files were frozen after the pilots; every reported run used them unchanged.

## Message layout

Every participant sees the discussion as a running chat, identical for all models: the agent
system prompt, the discussion seed as one user message, then the turns so far (the speaker's own
turns as assistant messages, everyone else's as user messages prefixed `Person k: `). The
follow-up and the acceptance probe are per-call instructions appended at the end, so they carry
no transcript placeholder. The aggregator is not a participant and receives the transcript as
text through `{discussion_transcript}` in `shared/aggregation_task.txt`.
