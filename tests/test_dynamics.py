from dataclasses import replace

import numpy as np
import pytest

from gl_rk4 import GaussianDynamics, LandauModel, MomentumGrid, State, TemperatureQuench, Trajectory, rk4_step

MODEL = LandauModel()
GRID = MomentumGrid(n_k=200)


def test_radial_weights_integrate_a_gaussian():
    g = MomentumGrid(n_k=400, cutoff=12.0, dim=3)
    s = 0.7
    f = np.exp(-g.k**2 / (2 * s**2))
    # midpoint grid: the first half cell [0, dk/2] is left out, an O(dk^3) error
    assert np.isclose(g.weights @ f, (2 * np.pi * s**2) ** 1.5 / (2 * np.pi) ** 3, rtol=1e-5)


def test_rk4_is_fourth_order():
    errs = []
    for dt in (0.1, 0.05):
        y, t = np.array([1.0]), 0.0
        for _ in range(int(round(1 / dt))):
            y = rk4_step(lambda t, y: -y, t, y, dt)
            t += dt
        errs.append(abs(y[0] - np.exp(-1)))
    assert 14 < errs[0] / errs[1] < 18


def test_quadratic_limit_reproduces_eq_A23():
    """Without feedback and with phi = 0: D(k) -> T / (r(T) + r0 K k^2)."""
    T = 1.0
    dyn = GaussianDynamics(MODEL, T, GRID, fluctuation_feedback=False)
    state = State(0.0, np.zeros(3), np.zeros((GRID.n_k, 3, 3)))
    final, _ = dyn.run(state, 3.0, dt=1e-3, record_every=None)
    k2 = GRID.k**2
    for a in range(3):
        expected = T / (MODEL.r(T) + MODEL.stiffness[a] * k2)
        assert np.allclose(final.D[:, a, a], expected, rtol=1e-6)
    assert np.allclose(final.D[:, 0, 1], 0)


def test_equilibrium_is_stationary():
    dyn = GaussianDynamics(MODEL, 0.025, GRID)
    eq = dyn.equilibrium(0.025, t_relax=4.0)
    dphi, dD = dyn.derivatives(0.0, eq.phi, eq.D)
    assert np.abs(dphi).max() < 1e-6
    assert np.abs(dD).max() < 1e-6
    assert np.allclose(eq.phi, [3.440, 4.082, 6.950], atol=2e-3)  # initial state of the original code


def test_mirror_symmetry_phi2():
    """(phi_1, phi_2, X) -> (phi_1, -phi_2, X) is a symmetry of the dynamics."""
    dyn = GaussianDynamics(MODEL, TemperatureQuench(Tq=3.0), GRID)
    eq = dyn.equilibrium(0.025, t_relax=2.0)
    P = np.diag([1.0, -1.0, 1.0])
    mirrored = State(eq.t, P @ eq.phi, P @ eq.D @ P)
    a, _ = dyn.run(eq, 1.0, record_every=None)
    b, _ = dyn.run(mirrored, 1.0, record_every=None)
    assert np.allclose(b.phi, P @ a.phi)
    assert np.allclose(b.D, P @ a.D @ P)


def test_restart_reproduces_a_single_run(tmp_path):
    dyn = GaussianDynamics(MODEL, TemperatureQuench(Tq=3.0), GRID)
    start = replace(dyn.equilibrium(0.025, t_relax=2.0), t=-0.2)
    full, _ = dyn.run(start, 1.0)
    half, tr1 = dyn.run(start, 0.4)
    half.save(tmp_path / "restart.npz")
    second, tr2 = dyn.run(State.load(tmp_path / "restart.npz"), 1.0)
    assert np.allclose(second.phi, full.phi) and np.allclose(second.D, full.D)
    joined = tr1 + tr2
    joined.save(tmp_path / "traj.npz")
    loaded = Trajectory.load(tmp_path / "traj.npz")
    assert np.allclose(np.diff(loaded.t), 0.01)


def test_unstable_time_step_is_rejected():
    dyn = GaussianDynamics(MODEL, 0.025, MomentumGrid())
    with pytest.raises(ValueError):
        dyn.run(State(0.0, np.zeros(3), np.zeros((1000, 3, 3))), 1.0, dt=5e-3)


@pytest.mark.slow
def test_hidden_state_after_strong_quench():
    """Tq = 4: plateau R ~ 3.5 with phase ~ 0 (Figs. 5 and 12)."""
    dyn = GaussianDynamics(MODEL, TemperatureQuench(Tq=4.0), MomentumGrid(n_k=400))
    start = replace(dyn.equilibrium(0.025, t_relax=3.0), t=-0.5)
    _, tr = dyn.run(start, 8.0, record_every=0.05)
    i = tr.at(7.0)
    assert abs(tr.amplitude[i] - MODEL.hidden_state()[0][0]) < 0.15
    assert tr.phase[i] < 0.2
    # the lattice distortion recovers after the orbital amplitude (Fig. 5c, Fig. 13)
    t_R = tr.t[np.argmax((tr.t > 1) & (tr.amplitude > 3.0))]
    t_X = tr.t[np.argmax((tr.t > 1) & (tr.X > 3.4))]
    assert t_X > t_R
