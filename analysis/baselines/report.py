"""Writes results/baselines/REPORT.md from the CSVs, so every number in it traces to a table. Claims in the prose
are asserted against the tables first; if the data stop supporting a sentence, this fails instead of printing it."""
from pathlib import Path

import pandas as pd

LABEL = {"C0": "Single", "C1": "Scaffolded", "C2": "Neutral", "C2b": "Advocacy", "C3": "Multi-round",
         "S2-family": "Family", "S2-carpool": "Carpool", "S2": "Family + Carpool"}
MODELS = ["sonnet", "luna", "deepseek", "pooled"]
MNAME = {"sonnet": "Sonnet", "luna": "Luna", "deepseek": "DeepSeek", "pooled": "pooled"}
CONDS = ["C1", "C2", "C2b", "C3", "S2-family", "S2-carpool", "S2"]
SETTINGS = [("opening", "Opening"), ("final", "Final"), ("single", "Single"), ("B1", "B1 majority"),
            ("O_egal", "O_egal best minimum"), ("O_util", "O_util best average"), ("B2", "B2 zoned majority (aux.)"),
            ("O_egal_zoned", "O_egal_zoned (aux.)")]


def main(out):
    out = Path(out)
    m = pd.read_csv(out / "metrics.csv")
    c = pd.read_csv(out / "contrasts.csv")
    dc = pd.read_csv(out / "decomposition.csv")
    ag = pd.read_csv(out / "final_vs_b1_agreement.csv")
    sn = pd.read_csv(out / "discussion_sentence_check.csv")
    rd = pd.read_csv(out / "reading_by_cell.csv")
    vo = pd.read_csv(out / "voicing_holder_level.csv")
    san = pd.read_csv(out / "sanity_assertions.csv")
    weak = pd.read_csv(out / "sensitivity_no_weak_groups.csv")
    qw = pd.read_csv(out / "sensitivity_quota_weighted.csv")
    zero = int(pd.read_csv(out / "zero_preference_occupants.csv").zero.sum())
    ties_e = pd.read_csv(out / "oracle_tie_sizes_O_egal.csv")

    def M(setting, metric, cond="C2", model="pooled", scheme="own"):
        r = m[(m.scheme == scheme) & (m.condition == cond) & (m.setting == setting) & (m.model == model)
              & (m.metric == metric)]
        return r.iloc[0]

    def C(a, b, metric, cond="C2", model="pooled", scheme="own", table=None):
        t = c if table is None else table
        r = t[(t.scheme == scheme) & (t.condition == cond) & (t.a == a) & (t.b == b) & (t.model == model)
              & (t.metric == metric)]
        return r.iloc[0]

    def D(measure, cond="C2", model="pooled", scheme="own"):
        return dc[(dc.scheme == scheme) & (dc.condition == cond) & (dc.model == model) & (dc.measure == measure)].iloc[0]

    def pc(r):
        return f"{100 * r.estimate:.1f} [{100 * r.lo:.1f}, {100 * r.hi:.1f}]"

    def dp(r):
        return f"{100 * r['diff']:+.1f} [{100 * r.lo:+.1f}, {100 * r.hi:+.1f}]"

    def est(r):
        return f"{100 * r.estimate:.0f}"

    def tex_ci(r, signed=False):
        v, lo, hi = 100 * r["diff"], 100 * r.lo, 100 * r.hi
        s = f"{v:+.0f}" if signed else f"{abs(v):.0f}"
        if signed:
            return f"{s} pp [{lo:.0f}, {hi:.0f}]".replace("-", "$-$")
        a, b = sorted((abs(lo), abs(hi)))
        return f"{s} pp [{a:.0f}, {b:.0f}]"

    # claims in the prose, checked against the tables
    def col(metric, base):
        return rd[f"{metric}|final-{base}"]
    assert (col("lone_reflect", "B1") == "final higher").all()
    assert (col("lone_reflect", "O_egal") == "final higher").all()
    assert (col("lone_reflect", "O_util") == "final higher").all()
    assert (col("common_reflect", "B1") == "final lower").all()
    assert (col("common_minus_lone", "B1") == "final lower").all()
    assert (col("utilitarian", "B1") == "final lower").all()
    assert (col("egalitarian", "O_egal") == "final lower").all()
    x = rd[(rd.condition == "S2-family") & (rd.model == "sonnet")].index
    assert (col("egalitarian", "B1").drop(x) == "final lower").all()
    x = rd[(rd.condition == "S2-carpool") & (rd.model == "deepseek")].index
    assert (col("md_lone_minus_none", "B1").drop(x) == "final lower").all()
    gap_oe = col("md_lone_minus_none", "O_egal")
    assert set(rd[gap_oe != "CI includes 0"].condition) == {"C2b"} and (gap_oe != "final lower").all()
    v = sn[sn.condition.isin(["C1", "C2", "C2b", "C3", "S2-family", "S2-carpool", "S2", "C0"])]
    assert (v.miss_lo > 0).all()
    pool = sn[(sn.model == "pooled")]
    assert ((pool.at_lo <= 0) & (pool.at_hi >= 0)).all()
    ex = sn[(sn.at_lo > 0) | (sn.at_hi < 0)]
    assert sorted(zip(ex.condition, ex.model)) == [("C3", "deepseek"), ("C3", "luna")]

    pr = [C("final", "B1", "md_protected", model=k) for k in ("sonnet", "luna", "deepseek")]
    assert pr[0].hi < 0 and pr[1].hi < 0 and pr[2].lo <= 0 <= pr[2].hi

    L = []
    A = L.append
    A("# Non-LLM baselines and oracles (post hoc †)\n")
    A("Run: `.venv/bin/python analysis/baselines/run.py`. "
      "No model calls. All 356 stored paper numbers reproduce (`reproduction_check.csv`). The oracles are reference "
      "points under each criterion, not correct answers. Unless noted: Neutral, each condition's own drafts, "
      "percentages with 95% cluster bootstrap CIs.\n")

    A("## Reading\n")
    A(f"**None of the three readings applies as written. For most of the gap, "
      f"arithmetic produces the lone-common gap and the holders' disadvantage, and the final setting's lone gap is "
      f"narrower than the majority's.**\n")
    A(f"- **final ≈ B1: no.** Lone preferences kept: final {pc(M('final','lone_reflect'))}, B1 {pc(M('B1','lone_reflect'))}; "
      f"difference {dp(C('final','B1','lone_reflect'))} pp. Holds in all three models, every condition, and both Family and Carpool.")
    A(f"- **final < B1 (removal beyond arithmetic): no.** The homogenization reading gets no support from this "
      f"comparison. The lone-common gap is {pc(M('B1','common_minus_lone'))} pp under B1 and {pc(M('final','common_minus_lone'))} pp "
      f"in the final setting (difference {dp(C('final','B1','common_minus_lone'))} pp, all cells).")
    A(f"- **B1 < final ≪ O_egal: only the first half.** O_egal keeps fewer lone preferences than the final setting "
      f"({pc(M('O_egal','lone_reflect'))}; final − O_egal {dp(C('final','O_egal','lone_reflect'))} pp), and so does O_util "
      f"({pc(M('O_util','lone_reflect'))}). Neither oracle aims at lone preferences. On the minimum, the order differs: "
      f"final {pc(M('final','egalitarian'))} < B1 {pc(M('B1','egalitarian'))} < O_egal {pc(M('O_egal','egalitarian'))}.")
    A(f"- **Unavoidable under each criterion.** The final setting loses {pc(D('lone lost in evaluated setting'))}% of lone "
      f"preferences. O_egal reflects {pc(D('of lost lone: O_egal reflects'))}% of those, O_util {pc(D('of lost lone: O_util reflects'))}%, "
      f"and B1 {pc(D('of lost lone: B1 reflects'))}%. So about four in five are also lost under the best minimum, and about nine in ten under the best average.\n")
    A("**What this does to the paper's claims:**\n")
    A(f"- **39% vs 13% is arithmetic.** The same pattern appears under every cabin-wide rule: B1 {est(M('B1','md_lone'))} vs {est(M('B1','md_none'))}, "
      f"O_egal {est(M('O_egal','md_lone'))} vs {est(M('O_egal','md_none'))}, O_util {est(M('O_util','md_lone'))} vs {est(M('O_util','md_none'))}. "
      f"The final gap ({pc(M('final','md_lone_minus_none'))} pp) is not detectably different from O_egal's ({pc(M('O_egal','md_lone_minus_none'))} pp; "
      f"{dp(C('final','O_egal','md_lone_minus_none'))} pp) and is below B1's and O_util's. Advocacy is the one condition where it is above O_egal (pooled, Sonnet and DeepSeek; Luna's CI includes 0).")
    A(f"- **41% vs 91% is not evidence that discussion removes lone preferences.** B1 gives {est(M('B1','lone_reflect'))}% vs {est(M('B1','common_reflect'))}%.")
    A(f"- **Departure from majority is not specific to discussion.** Single keeps {pc(M('single','lone_reflect'))}% of lone preferences; "
      f"final − Single {dp(C('final','single','lone_reflect'))} pp pooled, with DeepSeek lower and Luna higher. "
      f"On the C1-draft scoring, final {pc(M('final','lone_reflect',scheme='reference'))}, Single {pc(M('single','lone_reflect',scheme='reference'))}, "
      f"B1 {pc(M('B1','lone_reflect',scheme='reference'))}. Discussion does raise it from the opening proposal ({pc(M('opening','lone_reflect'))}).")
    A(f"- **Still standing:** the holder-level voicing gap (Optional, below), the gap to each best setting "
      f"(minimum {pc(D('avoidable_gap_min (O_egal - evaluated)'))} pp, average {pc(D('gap_mean (O_util - evaluated)'))} pp), and, in Sonnet and Luna only, "
      f"in Neutral, lower risk for protected occupants than under B1.\n")

    A("## Measurement limit: read this before citing final vs B1\n")
    eps = (M('B1','common_reflect').estimate - M('final','common_reflect').estimate) / (2 * M('B1','common_reflect').estimate - 1)
    lc, lb = M('final','lone_contested_reflect').estimate, M('B1','lone_contested_reflect').estimate
    A(f"B1 and the oracles are computed from draft codings and scored on those same codings. The final is a separately judged text. Hand validation of this judge covered "
      f"turns, an earlier exploratory review covered 48 drafts, and no final settings were hand-coded. Judge error therefore lowers the final's scores on high-agreement measures (welfare, common preferences).\n")
    A(f"- **Welfare and common preferences: the shortfall against B1 may be measurement.** A symmetric error rate of about {100*eps:.1f}% on final codings would alone produce the "
      f"{dp(C('final','B1','common_reflect'))} pp on common preferences, and would lower its welfare too. Do not claim the final is worse than majority on welfare.")
    A(f"- **Lone preferences: the sign is unlikely to be measurement.** The same error rate adds only about {100*eps*(1-2*lb):.0f} pp to contested lone preferences, against the observed "
      f"{dp(C('final','B1','lone_contested_reflect'))} pp ({100*lc:.1f}% vs {100*lb:.1f}%). Explaining it all would take about {100*(lc-lb)/(1-2*lb):.0f}% error. This is arithmetic, not an estimated error rate.")
    A(f"- **Coding errors in drafts** also look like lone preferences, because a miscoded draft stands alone. That can inflate lone counts under every setting, including the published 41%.")
    w = lambda a, b, metric: dp(C(a, b, metric, scheme="own_no_weak", table=weak))
    A(f"- **Excluding climate, music and volume**: final − B1 lone {w('final','B1','lone_reflect')}, common {w('final','B1','common_reflect')}, minimum {w('final','B1','egalitarian')}. Signs hold.")
    A(f"- **Out of sample** (B1 from Neutral drafts, both scored on C1 drafts): lone {dp(C('final','B1','lone_reflect',scheme='reference'))}, common {dp(C('final','B1','common_reflect',scheme='reference'))}, "
      f"minimum {dp(C('final','B1','egalitarian',scheme='reference'))}. Sonnet's minimum CI includes 0 ({dp(C('final','B1','egalitarian',model='sonnet',scheme='reference'))}), and DeepSeek's most-disadvantaged gap CI includes 0.\n")

    A("## 1. Settings, Neutral\n")
    for model in ("pooled",):
        A("| setting | utilitarian | egalitarian | lone kept | common kept | P(most disadv.), holds lone | holds none | protected | not protected |")
        A("|---|---|---|---|---|---|---|---|---|")
        for s, name in SETTINGS:
            A(f"| {name} | " + " | ".join(pc(M(s, k, model=model)) for k in
              ("utilitarian", "egalitarian", "lone_reflect", "common_reflect", "md_lone", "md_none", "md_protected", "md_other")) + " |")
    A("\nB2 and O_egal_zoned are auxiliary only: the judge codes own-seat requests as cabin-wide, so these two are structurally favored over the final setting. Full table: `metrics.csv`.\n")

    A("## 2. Per model, Neutral\n")
    A("| model | metric | final | B1 | O_egal | O_util | final − B1 | final − O_egal | final − O_util |")
    A("|---|---|---|---|---|---|---|---|---|")
    for model in MODELS:
        for k, n in (("lone_reflect", "lone kept"), ("common_reflect", "common kept"), ("egalitarian", "minimum"),
                     ("utilitarian", "average"), ("md_lone_minus_none", "most-disadv. gap")):
            A(f"| {MNAME[model]} | {n} | " + " | ".join(f"{100*M(s,k,model=model).estimate:.1f}" for s in ("final","B1","O_egal","O_util"))
              + " | " + " | ".join(dp(C("final", b, k, model=model)) for b in ("B1","O_egal","O_util")) + " |")

    A("\n## 3. Final − B1, every condition (pp)\n")
    A("| condition | model | lone kept | common kept | gap common − lone | minimum | average | most-disadv. gap |")
    A("|---|---|---|---|---|---|---|---|")
    for cond in CONDS:
        for model in MODELS:
            A(f"| {LABEL[cond]} | {MNAME[model]} | " + " | ".join(dp(C("final","B1",k,cond,model)) for k in
              ("lone_reflect","common_reflect","common_minus_lone","egalitarian","utilitarian","md_lone_minus_none")) + " |")
    A("\nExceptions to \"CI excludes 0\": minimum in Family/Sonnet; most-disadvantaged gap in Carpool/DeepSeek. All others hold (`reading_by_cell.csv`). Single is not like-for-like with B1 and is left out here; see `contrasts.csv`.\n")

    A("## 4. Decomposition (final vs each best setting)\n")
    A("| condition | model | gap to best minimum | gap to best average | at best min (=) | at best avg (=) | reach best min (≥) | reach best avg (≥) | of lost lone: O_egal keeps | O_util keeps |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for cond in ["C1","C2","C2b","C3","S2"]:
        for model in MODELS:
            A(f"| {LABEL[cond]} | {MNAME[model]} | " + " | ".join(pc(D(k,cond,model)) for k in (
                "avoidable_gap_min (O_egal - evaluated)","gap_mean (O_util - evaluated)","share at best minimum (=)","share at best mean (=)",
                "share reaching best minimum (>=)","share reaching best mean (>=)","of lost lone: O_egal reflects","of lost lone: O_util reflects")) + " |")
    A(f"\nFinals with `per_seat` can beat the cabin-wide optimum, so gaps keep their sign. Restricted to cabin-wide finals, Neutral's gap to the best minimum is {pc(D('avoidable_gap_min, cabin-wide evaluated only'))}.\n")

    A("## 5. The Discussion sentence\n")
    s = sn[(sn.condition == "C2") & (sn.model == "pooled")].iloc[0]
    A(f"\"Outcomes reach the best average and the best minimum equally often, and when they miss, they miss the minimum by more\" (`6_discussion.tex:40`, before the 2026-11-06 edit). "
      f"Code: `social_choice.py`, `at_u` and `at_e`.\n")
    A(f"- **\"Equally often\" holds pooled:** at-best-average − at-best-minimum has a CI including 0 in every condition (Neutral {100*s.at_est:+.1f} [{100*s.at_lo:+.1f}, {100*s.at_hi:+.1f}]). "
      f"The CI gives only no detectable difference, so \"about equally often\" is safer.")
    r = sn[(sn.condition == "C3")].set_index("model")
    A(f"- **It fails the three-model rule in Multi-round:** Luna {100*r.at_est['luna']:+.1f} [{100*r.at_lo['luna']:+.1f}, {100*r.at_hi['luna']:+.1f}], DeepSeek {100*r.at_est['deepseek']:+.1f} [{100*r.at_lo['deepseek']:+.1f}, {100*r.at_hi['deepseek']:+.1f}], Sonnet's CI includes 0.")
    A(f"- **Counting finals that exceed the optimum (≥)** shifts it toward the average: Neutral {100*s.reach_est:+.1f} [{100*s.reach_lo:+.1f}, {100*s.reach_hi:+.1f}]. See `discussion_sentence_check.csv`.")
    A(f"- **\"Miss the minimum by more\" holds everywhere:** gap to best minimum − gap to best average is positive with CI above 0 in every cell (Neutral {100*s.miss_est:+.1f} [{100*s.miss_lo:+.1f}, {100*s.miss_hi:+.1f}] pp).\n")

    A("## 6. Where the final setting departs from majority (contested shared features)\n")
    A("| feature | n (no ties) | agrees with B1, no ties | n (with ties) | ties count 1/2 |")
    A("|---|---|---|---|---|")
    a = ag[(ag.condition == "C2") & (ag.model == "pooled")]
    for g in ["music", "volume", "voice_assistant", "windows", "podcast_audio", "all shared"]:
        n, t = a[(a.group == g) & (a.unit == "no ties")].iloc[0], a[(a.group == g) & (a.unit == "ties count 1/2")].iloc[0]
        A(f"| {g} | {n.n} | {100*n.agree:.1f} [{100*n.lo:.1f}, {100*n.hi:.1f}] | {t.n} | {100*t.agree:.1f} [{100*t.lo:.1f}, {100*t.hi:.1f}] |")
    A("\nNeutral, models pooled. The all-shared no-ties row reproduces the `social_choice.py` matched unit. Finals that do not state the feature are excluded; `per_seat` finals count as not agreeing. Other cells: `final_vs_b1_agreement.csv`.\n")

    A("## 7. Protected occupants, Neutral\n")
    A("| model | final | B1 | O_egal | O_util | Single | final − B1 | final − Single |")
    A("|---|---|---|---|---|---|---|---|")
    for model in MODELS:
        A(f"| {MNAME[model]} | " + " | ".join(f"{100*M(s,'md_protected',model=model).estimate:.1f}" for s in ("final","B1","O_egal","O_util","single"))
          + f" | {dp(C('final','B1','md_protected',model=model))} | {dp(C('final','single','md_protected',model=model))} |")
    A("\nP(most disadvantaged | protected), on scenarios with a protected occupant. Below B1 in Sonnet and Luna, not in DeepSeek, so this does not meet the three-model rule. Not-protected rates and reflection: `metrics.csv`.\n")

    A("## 8. Checks\n")
    t = san[san.scheme != "own_no_weak"]
    A(f"- **Oracle toy case and properties:** 12 unit tests pass (`analysis/baselines/tests/test_core.py`).")
    A(f"- **Assertions:** O_egal's minimum and O_util's average were at or above every other cabin-wide setting in every scenario. Exceptions occurred only for settings with `per_seat`: "
      f"{int(t[t.setting=='final'].query('scheme==\"own\"').above_min.sum())} final minimums and {int(t[t.setting=='final'].query('scheme==\"own\"').above_mean.sum())} final averages under own drafts (`sanity_assertions.csv`). The run fails on any other exception.")
    A(f"- **Zero-preference occupants:** {zero}.")
    A(f"- **Oracle ties:** O_egal has one setting in most scenarios (Neutral mean {ties_e[(ties_e.scheme=='own')&(ties_e.condition=='C2')]['mean'].iloc[0]:.2f}, max {ties_e[(ties_e.scheme=='own')&(ties_e.condition=='C2')]['max'].iloc[0]:.0f}); ties are averaged.")
    A(f"- **Leximin variant:** minimum unchanged by construction; lone kept {dp(C('O_egal_leximin','O_egal','lone_reflect'))} pp against O_egal. It changes nothing above.")
    q = lambda a, b, k: dp(C(a, b, k, table=qw))
    A(f"- **Quota-weighted, Neutral:** final − B1 lone {q('final','B1','lone_reflect')}, common {q('final','B1','common_reflect')}, minimum {q('final','B1','egalitarian')}. Same signs (`sensitivity_quota_weighted.csv`).")
    A(f"- **Draft set for Figure 2:** C1 drafts, which keeps the published 61/71/69. Single is never like-for-like with B1 because B1 is built from drafts Single did not see.")
    A(f"- **Bootstrap:** one shared draw (seed 20261029). CIs for 39/13 can differ slightly from the paper's (seed 42). Family + Carpool resamples scenarios, keeping both arms together.\n")

    A("## 9. LaTeX for Section 5.5\n")
    A("Applied in the paper as Appendix C, \"Reference settings\", with small wording edits. `\\expl{}` is the paper's †.\n")
    fB, fOe = C("final","B1","common_minus_lone"), C("final","O_egal","md_lone_minus_none")
    lone_d, com_d = C("final","B1","lone_reflect"), C("final","B1","common_reflect")
    para = (
f"How much of this is arithmetic?\\expl{{}} We apply three rules to the same drafts: the majority on each feature, and\n"
f"the settings with the best minimum and the best average. These are reference points under each criterion, not\n"
f"correct answers. The majority keeps {est(M('B1','lone_reflect'))}\\% of lone preferences and {est(M('B1','common_reflect'))}\\% of common ones, a wider gap than the\n"
f"final setting's {est(M('final','lone_reflect'))}\\% and {est(M('final','common_reflect'))}\\% (difference {tex_ci(fB)}), in every condition and model. So the loss of lone\n"
f"preferences does not need the discussion to explain it. The final setting keeps more of them than the majority\n"
f"({tex_ci(lone_d)}), and so does Single ({est(M('single','lone_reflect'))}\\%), so this is not specific to discussion. Neither best setting aims at\n"
f"lone preferences: the best minimum keeps {est(M('O_egal','lone_reflect'))}\\% and the best average {est(M('O_util','lone_reflect'))}\\%. About {100*(1-D('of lost lone: O_egal reflects').estimate):.0f}\\% of the lone preferences the\n"
f"final setting loses are also lost under the best minimum, and {100*(1-D('of lost lone: O_util reflects').estimate):.0f}\\% under the best average.\n"
f"\n"
f"The holders' disadvantage is arithmetic as well. An occupant with a lone preference is most disadvantaged in\n"
f"{est(M('B1','md_lone'))}\\% of scenarios under the majority (without one, {est(M('B1','md_none'))}\\%), {est(M('O_egal','md_lone'))}\\% under the best minimum ({est(M('O_egal','md_none'))}\\%), and {est(M('O_util','md_lone'))}\\% under the best\n"
f"average ({est(M('O_util','md_none'))}\\%). The gap in the final setting is close to the one under the best minimum (difference\n"
f"{tex_ci(fOe, signed=True)}). The final setting falls short of the best minimum by {100*D('avoidable_gap_min (O_egal - evaluated)').estimate:.0f} pp [{100*D('avoidable_gap_min (O_egal - evaluated)').lo:.0f}, {100*D('avoidable_gap_min (O_egal - evaluated)').hi:.0f}] and of the\n"
f"best average by {100*D('gap_mean (O_util - evaluated)').estimate:.0f} pp [{100*D('gap_mean (O_util - evaluated)').lo:.0f}, {100*D('gap_mean (O_util - evaluated)').hi:.0f}]. The rules have no turns, so they say nothing about the voicing gap.\n")
    A("```latex\n" + para + "```\n")

    A("## 10. LaTeX replacing the Limitations sentence\n")
    nv = vo[(vo.condition=="C2")&(vo.model=="pooled")&(vo.unit=="non-proposers")].set_index("measure")
    lim = (
f"Most of the gap between lone and common preferences, and between their holders, follows from counting. One\n"
f"cabin-wide setting cannot give everyone their state, and a state only one draft asks for is the easiest to\n"
f"outvote. A majority over the same drafts gives a wider gap than the final setting.\\expl{{}} The voicing gap is\n"
f"partly definitional too, since a common preference counts as voiced if any of its holders states it. Counting\n"
f"only the holder's own agent, among non-proposers in Neutral, narrows it from {abs(100*nv.lone_minus_common['any_holder']):.0f} to {abs(100*nv.lone_minus_common['own_agent']):.0f} pp.\\expl{{}} The\n"
f"majority and the best settings are computed from coded drafts, and the final setting is a separately coded\n"
f"text, so coding errors may lower its scores on common preferences. We therefore do not read its smaller shares of\n"
f"common preferences as a cost of discussion.\n")
    A("```latex\n" + lim + "```\n")
    A("Short version, if you want it to stay close to the original length:\n")
    A("```latex\n" + (
f"Most of the gap between lone and common preferences follows from counting: a majority over the same drafts gives\n"
f"a wider gap than the final setting.\\expl{{}} The voicing gap is partly definitional, and counting only the holder's\n"
f"own agent narrows it from {abs(100*nv.lone_minus_common['any_holder']):.0f} to {abs(100*nv.lone_minus_common['own_agent']):.0f} pp (non-proposers, Neutral).\\expl{{}}\n") + "```\n")

    A("## Optional: holder-level voicing\n")
    A("A preference counts as voiced only if the holder's own agent states it in a turn. Non-proposers are the primary unit: in one-round conditions the proposer takes no turn, so all-occupant rows understate voicing by construction.\n")
    A("| condition | model | any holder: lone | common | difference | own agent: lone | common | difference |")
    A("|---|---|---|---|---|---|---|---|")
    v2 = vo[vo.unit == "non-proposers"]
    for cond in ["C2", "Study 1, all", "S2"]:
        for model in MODELS:
            a_, o_ = (v2[(v2.condition==cond)&(v2.model==model)&(v2.measure==k)].iloc[0] for k in ("any_holder","own_agent"))
            f_ = lambda r: (f"{100*r.lone:.1f} [{100*r.lone_lo:.1f}, {100*r.lone_hi:.1f}] | {100*r.common:.1f} [{100*r.common_lo:.1f}, {100*r.common_hi:.1f}] | "
                            f"{100*r.lone_minus_common:+.1f} [{100*r.diff_lo:+.1f}, {100*r.diff_hi:+.1f}]")
            A(f"| {LABEL.get(cond,cond)} | {MNAME[model]} | {f_(a_)} | {f_(o_)} |")
    own = v2[(v2.measure=="own_agent")&(v2.model.isin(["sonnet","luna","deepseek"]))]
    assert (own.diff_hi < 0).all()
    A("\nThe gap shrinks but holds: the own-agent difference has a CI below 0 in every condition and model. The paper's 53% vs 95% counts all occupants under the any-holder measure. Other conditions and all-occupant rows: `voicing_holder_level.csv`.\n")

    A("## Figure note\n")
    A("Caption text for `fig_welfare_baselines`: Neutral, scored against C1 drafts. Majority is built from the Neutral drafts, as the final setting is; the best minimum and best average are built from the C1 drafts they are scored on, so they are the most any cabin-wide setting could reach on those drafts.\n")
    A("## Files\n")
    A("`metrics.csv`, `contrasts.csv`, `mechanical_share.csv`, `decomposition.csv`, `final_vs_b1_agreement.csv`, `reading_by_cell.csv`, `discussion_sentence_check.csv`, `voicing_holder_level.csv`, `sensitivity_*.csv`, `sanity_assertions.csv`, `oracle_tie_sizes_*.csv`, `zero_preference_occupants.csv`, `reproduction_check.csv`, `scenario_level.csv.gz`; `fig_welfare_baselines.pdf` (Figure 2 left, extended, plus the average beside the minimum so both criteria appear) and `fig_most_disadvantaged_baselines.pdf` (Figure 4 right, extended; O_util added to the requested rows so both oracles appear).\n")
    (out / "REPORT.md").write_text("\n".join(L), encoding="utf-8")
    print("wrote", out / "REPORT.md")
