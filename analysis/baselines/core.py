"""Baselines and oracles on one scenario. Pure numpy, no data access.

P: preference matrix (4 seats x G groups); state index 0/1, -1 = the draft states nothing.
S: setting stack (n x 4 x G), same coding; -1 = the setting gives nothing. A stack is a set of equally
weighted settings (tie resolutions), so every metric is the exact expectation under random tie-breaking.
"""
from itertools import product

import numpy as np

TOL = 1e-9


def combos(n):
    return np.array(list(product((0, 1), repeat=n)), dtype=np.int8).reshape(-1, n)


def cabin(c):
    """Cabin-wide settings (n x G) as a stack."""
    return np.repeat(c[:, None, :], 4, axis=1)


def rates(S, P):
    """(reflected n x 4 x G, reflection n x eligible, eligible mask). Occupants with no preference are excluded."""
    stated = P >= 0
    refl = (S == P[None]) & stated
    n = stated.sum(1)
    elig = n > 0
    return refl, refl.sum(2)[:, elig] / n[elig], elig


def plurality(P):
    """All tie resolutions of the group-wise majority (n x G); -1 where no draft states the group."""
    opts = []
    for g in range(P.shape[1]):
        c0, c1 = (P[:, g] == 0).sum(), (P[:, g] == 1).sum()
        opts.append([-1] if c0 + c1 == 0 else [0] if c0 > c1 else [1] if c1 > c0 else [0, 1])
    return np.array(list(product(*opts)), dtype=np.int8)


def b1(P):
    return cabin(plurality(P))


def b2(P, separable):
    """Own state on separable groups, majority on shared groups."""
    sh = P.copy()
    sh[:, separable] = -1
    S = cabin(plurality(sh))
    S[:, :, separable] = P[:, separable]
    return S


def _dedupe(S, P):
    """Settings differing only where nobody has a preference are one setting for every metric."""
    masked = np.where(P[None] >= 0, S, -1)
    return np.unique(masked.reshape(len(S), -1), axis=0).reshape(-1, *P.shape).astype(np.int8)


def _select(S, P, first, second):
    """Lexicographic maximum on (first, second) of ('min'|'mean')."""
    _, r, _ = rates(S, P)
    f = {"min": r.min(1), "mean": r.mean(1)}
    keep = f[first] >= f[first].max() - TOL
    keep &= f[second] >= f[second][keep].max() - TOL
    return _dedupe(S[keep], P)


def all_cabin(G):
    return cabin(combos(G))


def o_egal(P):
    return _select(all_cabin(P.shape[1]), P, "min", "mean")


def o_util(P):
    return _select(all_cabin(P.shape[1]), P, "mean", "min")


def o_leximin(P):
    """Full leximin: sorted reflection vector maximized lexicographically."""
    S = all_cabin(P.shape[1])
    _, r, _ = rates(S, P)
    srt = np.round(np.sort(r, axis=1), 9)
    best = max(map(tuple, srt))
    return _dedupe(S[(srt == np.array(best)).all(1)], P)


def o_egal_zoned(P, separable):
    """Separable groups per seat (each occupant's own state is dominant), 2^shared combinations searched."""
    shared = ~separable
    c = combos(int(shared.sum()))
    S = np.zeros((len(c), 4, P.shape[1]), dtype=np.int8)
    S[:, :, shared] = c[:, None, :]
    S[:, :, separable] = P[:, separable]
    return _select(S, P, "min", "mean")


def bounds(P):
    """(max mean, max min) over all cabin-wide settings."""
    _, r, _ = rates(all_cabin(P.shape[1]), P)
    return r.mean(1).max(), r.min(1).max()


def pref_masks(P):
    """Boolean 4 x G masks: lone, common, lone with an opposing draft, lone with no opposing draft."""
    stated = P >= 0
    k = np.array([[(P[:, g] == P[s, g]).sum() for g in range(P.shape[1])] for s in range(4)])
    lone = stated & (k == 1)
    both = ((P == 0).any(0) & (P == 1).any(0))[None, :]
    return lone, stated & (k > 1), lone & both, lone & ~both


def score(S, P, protected=None, umax=None, emax=None):
    """Numerators and denominators of every scenario-level metric, averaged over the stack."""
    refl, r, elig = rates(S, P)
    lone, common, lone_c, lone_u = pref_masks(P)
    u, e = r.mean(1), r.min(1)
    tied = r == e[:, None]  # same exact tie rule as e3_agreement.py
    w = tied / tied.sum(1, keepdims=True)
    holder = lone.any(1)[elig]
    out = {"u": u.mean(), "e": e.mean(), "one": 1.0, "n_elig": int(elig.sum())}
    for name, m in (("lone", lone), ("common", common), ("lone_c", lone_c), ("lone_u", lone_u)):
        out[f"{name}_k"] = refl[:, m].sum(1).mean()
        out[f"{name}_n"] = int(m.sum())
    out["md_lone_k"], out["md_lone_n"] = w[:, holder].sum(1).mean(), int(holder.sum())
    out["md_none_k"], out["md_none_n"] = w[:, ~holder].sum(1).mean(), int((~holder).sum())
    pm = np.zeros(4, bool) if protected is None else protected
    pe = pm[elig]
    has = bool(pe.any())
    out["md_prot_k"], out["md_prot_n"] = (w[:, pe].sum(1).mean(), int(pe.sum())) if has else (0.0, 0)
    out["md_other_k"], out["md_other_n"] = (w[:, ~pe].sum(1).mean(), int((~pe).sum())) if has else (0.0, 0)
    pp = (P >= 0) & pm[:, None]
    out["prot_k"], out["prot_n"] = refl[:, pp].sum(1).mean(), int(pp.sum())
    if umax is not None:
        at_u, at_e = np.isclose(u, umax), np.isclose(e, emax)  # as social_choice.py
        ab_u, ab_e = u > umax + TOL, e > emax + TOL
        out.update(at_u=at_u.mean(), at_e=at_e.mean(), above_u=ab_u.mean(), above_e=ab_e.mean(),
                   reach_u=(at_u | ab_u).mean(), reach_e=(at_e | ab_e).mean())
    return out


def lost_lone(final, P, others):
    """Among lone preferences the final setting does not reflect: count, and the expected number each other
    setting (name -> stack) reflects."""
    lone = pref_masks(P)[0]
    lost = lone & ~rates(final, P)[0][0]
    out = {"lost_n": int(lost.sum())}
    for name, S in others.items():
        out[f"lost_{name}_k"] = rates(S, P)[0][:, lost].sum(1).mean()
    return out
