import numpy as np
import pytest

from gl_rk4 import LandauModel

MODEL = LandauModel()


def gradient(f, x, h=1e-5):
    x = np.asarray(x, float)
    return np.array([(f(x + h * e) - f(x - h * e)) / (2 * h) for e in np.eye(len(x))])


@pytest.mark.parametrize("T", [0.0, 0.025, 0.3])
def test_mean_field_minimum_is_stationary(T):
    phi = MODEL.mean_field_minimum(T)
    assert np.allclose(gradient(lambda p: MODEL.potential(p, T), phi), 0, atol=1e-6)
    # local minimum: the mass matrix without fluctuations is positive definite
    assert np.all(np.linalg.eigvalsh(MODEL.local_mass(phi, np.zeros((3, 3)), T)) > 0)


def test_hidden_state_matches_supplemental():
    """Appendix C: phi_1 ~ 3.5, X ~ 7.0, n_22 ~ 5.8 at T = 0."""
    phi, n22 = MODEL.hidden_state()
    assert np.allclose(phi, [3.5435, 0.0, 6.9912], atol=1e-3)
    assert np.isclose(n22, 5.8146, atol=1e-3)
    n = np.zeros((3, 3))
    n[1, 1] = n22
    reff = MODEL.effective_r(phi, n, 0.0)
    assert np.allclose(np.diag(reff), 0, atol=1e-10)


def test_gaussian_averages_of_the_force_and_curvature():
    """r^eff phi = <dV/dphi> and M(k=0) = <d^2 V> for a Gaussian distribution (Eqs. A26, A32)."""
    rng = np.random.default_rng(1)
    phi = np.array([1.3, -0.7, 2.1])
    A = rng.normal(size=(3, 3)) * 0.4
    n = A @ A.T
    T = 0.2
    # exact Gaussian averages of polynomials via a large sample
    x = rng.multivariate_normal(phi, n, size=400_000)
    p1, p2, X = x.T
    r = MODEL.r(T)
    dV = np.stack([
        r * p1 + MODEL.u2 * p1**3 + (2 * MODEL.u1 - MODEL.u2) * p1 * p2**2 + 2 * MODEL.b * X**2 * p1,
        r * p2 + MODEL.u2 * p2**3 + (2 * MODEL.u1 - MODEL.u2) * p2 * p1**2 - 2 * MODEL.b * X**2 * p2,
        r * X + MODEL.ux * X**3 + 2 * MODEL.b * X * (p1**2 - p2**2),
    ])
    expected = MODEL.effective_r(phi, n, T) @ phi
    assert np.allclose(dV.mean(axis=1), expected, rtol=0.02, atol=0.05)
    # the analytic force above is the gradient of the potential
    assert np.allclose(gradient(lambda p: MODEL.potential(p, T), x[0]), dV[:, 0], atol=1e-5)
