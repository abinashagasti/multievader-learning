"""1-vs-n target-guarding game: state, 1v1 Apollonius closed form, transition, rollout.

Conventions: target T at the origin, pursuer speed 1, evader j speed mu[j] < 1.
"""
from dataclasses import dataclass, field, replace

import numpy as np

T = np.zeros(2)
NEG_INF = -np.inf


@dataclass(frozen=True)
class State:
    P: np.ndarray        # pursuer position, shape (2,)
    E: np.ndarray        # evader positions, shape (n, 2) (captured rows are kept but ignored)
    mu: np.ndarray       # evader speeds, shape (n,)
    active: np.ndarray   # bool mask, shape (n,); True = not yet captured

    @property
    def remaining(self):
        return [int(j) for j in np.flatnonzero(self.active)]


def make_state(P, E, mu):
    E = np.atleast_2d(np.asarray(E, dtype=float))
    return State(np.asarray(P, dtype=float), E, np.asarray(mu, dtype=float),
                 np.ones(len(E), dtype=bool))


# --------------------------------------------------------------------------- 1v1
@dataclass(frozen=True)
class Capture:
    breach: bool
    r: float             # capture margin ||I - T||; -inf on breach
    tau: float           # capture time ||I - P||; nan on breach
    I: np.ndarray        # capture point; nan on breach


def apollonius(P, E, mu):
    """1v1 target guarding. Returns Capture for pursuer at P, evader at E, speed ratio mu."""
    P, E = np.asarray(P, float), np.asarray(E, float)
    C = (E - mu**2 * P) / (1 - mu**2)
    R = mu * np.linalg.norm(E - P) / (1 - mu**2)
    dC = np.linalg.norm(T - C)
    if dC <= R:
        return Capture(True, NEG_INF, np.nan, np.full(2, np.nan))
    I = C + R * (T - C) / dC
    return Capture(False, dC - R, float(np.linalg.norm(I - P)), I)


# --------------------------------------------------------------------- transition
def step(state, i):
    """Chase evader i to capture. Returns (new_state, Capture, breached_others).

    If evader i itself cannot be caught, new_state is None. breached_others lists evaders
    j != i with mu_j * tau >= ||E_j - T|| (they reach T during the chase); the new state
    is still returned (breached evaders are placed at T) so the caller decides what to do.
    """
    assert state.active[i], f"evader {i} already captured"
    cap = apollonius(state.P, state.E[i], state.mu[i])
    if cap.breach:
        return None, cap, []
    E = state.E.copy()
    active = state.active.copy()
    active[i] = False
    breached = []
    for j in state.remaining:
        if j == i:
            continue
        d = np.linalg.norm(E[j] - T)
        move = state.mu[j] * cap.tau
        if move >= d:
            breached.append(j)
            E[j] = T
        else:
            E[j] = E[j] + (T - E[j]) * (move / d)
    return replace(state, P=cap.I, E=E, active=active), cap, breached


# ------------------------------------------------------------------- objectives
@dataclass(frozen=True)
class Objective:
    """Pluggable objective: value = fold of per-capture margins with `combine`, starting at `init`.
    A breach always yields -inf."""
    name: str
    init: float
    combine: callable


BOTTLENECK = Objective("bottleneck", np.inf, min)
SUM = Objective("sum", 0.0, lambda acc, r: acc + r)


# ---------------------------------------------------------------------- rollout
@dataclass
class Rollout:
    order: list
    bottleneck: float    # -inf if any breach; +inf for an empty order
    total: float         # sum of margins of captures made before the first breach
    n_captured: int
    breach: bool
    details: list = field(default_factory=list)   # one dict per capture attempted
    value: float = None  # value under the chosen objective


def rollout(state, order, objective=BOTTLENECK):
    """Chase evaders in `order`; stop at the first breach. Records all objectives."""
    bott, total, n_cap, breach = np.inf, 0.0, 0, False
    value = objective.init
    details = []
    for i in order:
        P_before = state.P.copy()
        new, cap, breached = step(state, i)
        details.append(dict(evader=i, P_before=P_before, E_before=state.E.copy(),
                            r=cap.r, tau=cap.tau, I=cap.I, breached_others=breached))
        if cap.breach:
            breach = True
            break
        n_cap += 1
        bott = min(bott, cap.r)
        total += cap.r
        value = objective.combine(value, cap.r)
        state = new
        if breached:
            breach = True
            break
    if breach:
        bott, value = NEG_INF, NEG_INF
    return Rollout(list(order), bott, total, n_cap, breach, details, value)
