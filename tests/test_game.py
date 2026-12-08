import numpy as np
import pytest

from game import T, apollonius, make_state, rollout, step

rng = np.random.default_rng(0)


def random_1v1():
    while True:
        P = rng.uniform(-1, 1, 2)
        E = rng.uniform(3, 8) * np.array([np.cos(a := rng.uniform(0, 2 * np.pi)), np.sin(a)])
        mu = rng.uniform(0.5, 0.9)
        cap = apollonius(P, E, mu)
        if not cap.breach:
            return P, E, mu, cap


def test_capture_point_on_apollonius_circle():
    for _ in range(200):
        P, E, mu, cap = random_1v1()
        assert np.linalg.norm(cap.I - E) == pytest.approx(mu * np.linalg.norm(cap.I - P))


def test_capture_point_closest_to_target_and_r():
    for _ in range(200):
        P, E, mu, cap = random_1v1()
        C = (E - mu**2 * P) / (1 - mu**2)
        R = mu * np.linalg.norm(E - P) / (1 - mu**2)
        th = np.linspace(0, 2 * np.pi, 20000)
        pts = C[:, None] + R * np.vstack([np.cos(th), np.sin(th)])
        assert np.linalg.norm(cap.I - T) <= np.linalg.norm(pts - T[:, None], axis=0).min() + 1e-6
        assert cap.r == pytest.approx(np.linalg.norm(cap.I - T))


def test_breach_when_target_inside_circle():
    # evader adjacent to target, pursuer far: evader trivially wins
    assert apollonius([5, 0], [0.5, 0], 0.8).breach
    # and a case that is not a breach
    assert not apollonius([0.1, 0], [6, 0], 0.5).breach


def test_step_moves_other_evaders_and_flags_breach():
    s = make_state([0, 0], [[6, 0], [0, 6], [0, 0.5]], [0.5, 0.5, 0.9])
    new, cap, breached = step(s, 0)
    assert breached == [2]                       # the evader near T gets in during the chase
    s = make_state([0, 0], [[6, 0], [0, 6]], [0.5, 0.5])
    new, cap, breached = step(s, 0)
    assert breached == []
    assert np.allclose(new.P, cap.I) and not new.active[0]
    # evader 1 moved mu*tau straight toward T
    assert np.linalg.norm(new.E[1]) == pytest.approx(6 - 0.5 * cap.tau)


def test_rollout_n2_matches_hand_computation():
    # Symmetric-free hand case with pursuer at T: P=(0,0), evaders on the axes.
    # Chase A=(6,0), mu=.5: C=(8,0), R=.5*6/.75=4 -> I=(4,0), r=4, tau=4.
    # B=(0,6), mu=.5 moves 2 toward T -> (0,4). Pursuer (4,0), B=(0,4), mu=.5:
    # C=(-2*... ) computed below with the formulas directly.
    s = make_state([0, 0], [[6, 0], [0, 6]], [0.5, 0.5])
    r = rollout(s, [0, 1])
    P, E2 = np.array([4.0, 0.0]), np.array([0.0, 4.0])
    C = (E2 - 0.25 * P) / 0.75
    R = 0.5 * np.linalg.norm(E2 - P) / 0.75
    r2 = np.linalg.norm(C) - R
    assert r.details[0]["r"] == pytest.approx(4.0)
    assert r.details[1]["r"] == pytest.approx(r2)
    assert r.bottleneck == pytest.approx(min(4.0, r2)) and r.total == pytest.approx(4.0 + r2)
    assert r.n_captured == 2 and not r.breach
    # the other order is symmetric here
    assert rollout(s, [1, 0]).bottleneck == pytest.approx(r.bottleneck)
