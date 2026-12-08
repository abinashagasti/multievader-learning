"""1v1 demo: closed form vs. a time-stepped simulation, plus a breach case."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from game import T, apollonius, make_state, rollout


def simulate(P, E, mu, dt=1e-4, t_max=50.0):
    """Time-step: both players head straight for the closed-form capture point I.
    Returns (captured, final time, trajectories). Independent check of the geometry."""
    cap = apollonius(P, E, mu)
    if cap.breach:
        # evader just runs to T; pursuer chases it head-on
        target = lambda: T
    else:
        target = lambda: cap.I
    p, e, t = np.array(P, float), np.array(E, float), 0.0
    pp, ee = [p.copy()], [e.copy()]
    while t < t_max:
        aim = target()
        for x, s in ((p, 1.0), (e, mu)):
            d = aim - x
            n = np.linalg.norm(d)
            x += d / n * min(s * dt, n) if n > 0 else 0
        t += dt
        pp.append(p.copy()); ee.append(e.copy())
        if np.linalg.norm(e - T) < 1e-9:
            return False, t, np.array(pp), np.array(ee)       # evader reached T
        if np.linalg.norm(p - e) < 1e-3:
            return True, t, np.array(pp), np.array(ee)        # captured
    return False, t, np.array(pp), np.array(ee)


def draw(ax, P, E, mu, title):
    cap = apollonius(P, E, mu)
    captured, t, pp, ee = simulate(P, E, mu)
    C = (np.array(E) - mu**2 * np.array(P)) / (1 - mu**2)
    R = mu * np.linalg.norm(np.array(E) - P) / (1 - mu**2)
    th = np.linspace(0, 2 * np.pi, 400)
    ax.plot(C[0] + R * np.cos(th), C[1] + R * np.sin(th), "k:", lw=1, label="Apollonius circle")
    ax.plot(*pp.T, "b-", label="pursuer"); ax.plot(*ee.T, "r-", label="evader")
    ax.plot(*T, "g*", ms=14, label="target"); ax.plot(*P, "bo"); ax.plot(*E, "ro")
    if not cap.breach:
        ax.plot(*cap.I, "kx", ms=10, label="capture point I")
    ax.set_aspect("equal"); ax.set_title(title, fontsize=9); ax.legend(fontsize=7)
    print(f"{title}\n  closed form: breach={cap.breach}, r={cap.r:.4f}, tau={cap.tau:.4f}"
          f"\n  simulation : captured={captured}, t={t:.4f}, "
          f"|pursuer-T|={np.linalg.norm(pp[-1]-T):.4f}\n")


if __name__ == "__main__":
    P, mu = np.array([0.5, 0.3]), 0.6
    fig, axs = plt.subplots(1, 2, figsize=(11, 5))
    draw(axs[0], P, np.array([5.0, 2.0]), mu, "Capture (E far from T)")
    draw(axs[1], np.array([-3.0, 2.0]), np.array([1.5, -1.0]), 0.8, "Breach (E close to T, P far)")
    fig.tight_layout(); fig.savefig("demo_1v1.png", dpi=130)

    # Also exercise the rollout on a small 1v3 instance, all 6 orders
    import itertools
    s = make_state([0.5, 0.3], [[5, 2], [-4, 3], [3, -6]], [0.6, 0.7, 0.5])
    print("1v3 rollouts (bottleneck / sum / n_captured / breach):")
    for order in itertools.permutations(range(3)):
        r = rollout(s, order)
        print(f"  {order}: {r.bottleneck:8.4f} {r.total:8.4f} {r.n_captured} {r.breach}")
