# gl_rk4 — order-parameter dynamics with Gaussian fluctuations

Time-dependent Ginzburg–Landau (model A) dynamics of three coupled order
parameters and of their spatial fluctuations, after an ultrafast temperature
quench. The code reproduces the results of the Supplemental Material of a
manuscript in preparation, where the model describes two components of an
orbital order (φ₁, φ₂) coupled to a lattice distortion (X).

After a strong quench the fluctuations of φ₂ stay populated while the average
fields recover. The asymmetric fluctuations renormalise the free energy seen by
the order parameters and stabilise a transient **hidden state** with φ₂ ≈ 0,
which does not exist in equilibrium.

![Fig. 12 — trajectories in the (R, φ) plane](figures/fig12_polar.png)

The approach (Ginzburg–Landau dynamics of the average order parameter coupled
to the equal-time correlations of its fluctuations) follows the one used in

* F. Grandi and M. Eckstein, *Fluctuation control of nonthermal orbital order*,
  [Phys. Rev. B 103, 245117 (2021)](https://doi.org/10.1103/PhysRevB.103.245117)
  · [arXiv:2103.10876](https://arxiv.org/abs/2103.10876)
* F. Grandi, A. Picano, R. Thomale, D. M. Kennes and M. Eckstein,
  *Nonthermal order by disorder*,
  [Newton 1, 100169 (2025)](https://doi.org/10.1016/j.newton.2025.100169)
  · [arXiv:2412.02616](https://arxiv.org/abs/2412.02616)

## Model

Landau potential with a Z₂×Z₂×Z₂ symmetry (Eqs. A1–A3)

    V = ½ Σₐ r(T) φₐ² + u₁ φ₁²φ₂² + u₂/4 (φ₁² − φ₂²)² + uₓ/4 X⁴ + b X² (φ₁² − φ₂²),
    r(T) = r₀ (T/T_c − 1),

with stiffness ½ Σₐ r₀Kₐ (∇φₐ)² and relaxational dynamics
∂ₜφₐ = −Γₐ δF/δφₐ + ηₐ. The pump is modelled by the temperature profile
T(t) = Tᵢ + (T_q − Tᵢ) θ(t) e^(−t/τ).

In the **Gaussian approximation** the state is the average field φ̄ and the
equal-time correlation matrix D_ab(k) (Eqs. A26–A32):

    ∂ₜ φ̄ = −Γ r_eff φ̄
    ∂ₜ D(k) = 2ΓT − Γ M(k) D(k) − D(k) M(k) Γ
    M(k) = r_eff + 2 U ∘ φ̄φ̄ᵀ + diag(r₀K) k²,   r_eff = r(T) + U φ̄² + U_fl n,
    n_ab = ∫ d³k/(2π)³ D_ab(k)

which is integrated with fourth-order Runge–Kutta on a radial k grid
(1000 points, cutoff Λ_c = 2π).

## Results

| | |
|---|---|
| ![Fig. 13](figures/fig13_trajectory_3d.png) | ![Fig. 5](figures/fig5_time_traces.png) |
| **Fig. 13** — path from equilibrium through the high-temperature state to the hidden state (T_q = 4); ellipsoids: principal axes of the fluctuation matrix n_ab | **Fig. 5** — R, φ and X for T_q = 2 … 4 |

* The hidden state of the simulations agrees with the fixed point of the
  simplified equations of motion (Appendix C), computed analytically by
  `LandauModel.hidden_state()`: φ₁ = 3.54, X = 6.99, n₂₂ = 5.81.
* As in the paper, X recovers *after* the orbital amplitude R (Fig. 5c,
  Fig. 13). This ordering holds for Γₓ = 0.4; for Γₓ ≲ 0.3 the lattice
  mode recovers first, because the noise that populates its fluctuations
  scales as Γₓ T.
* The lifetime of the hidden state at T_q = 4 is t ≈ 11 here, about 20 %
  shorter than in the published figure; it is very sensitive to the distance
  from the threshold (compare T_q = 3.75 and 4).

## Usage

```bash
pip install -e ".[dev]"
pytest                                        # 13 tests (one slow), ~20 s

python examples/reproduce_figures.py --out figures   # Figs. 5, 12, 13 (~3 min)
python -m gl_rk4 --Tq 4.0 --t-end 15 --out run.npz   # single quench
python -m gl_rk4 --restart run_final.npz --t-end 30 --out run2.npz
```

As a library:

```python
from dataclasses import replace
from gl_rk4 import LandauModel, GaussianDynamics, TemperatureQuench

model = LandauModel(gamma=(0.35, 0.35, 0.4), K=(5.0, 0.1, 1.7))
dyn = GaussianDynamics(model, TemperatureQuench(Ti=0.025, Tq=4.0, tau=0.3))
start = replace(dyn.equilibrium(0.025), t=-1.0)
final, traj = dyn.run(start, t_end=15.0, dt=5e-4, snapshots=[4.0, 8.0])
traj.amplitude, traj.phase, traj.X, traj.n     # time series
traj.snapshots[8.0]                            # D(k) at t = 8
```

## Tests

The suite checks the physics, not only the code paths:

* the Gaussian averages ⟨∂V⟩ and ⟨∂²V⟩ against `effective_r` and the mass matrix;
* the quadratic limit D(k) → T / (r + r₀K k²) of Eq. (A23), which fixes the
  stiffness term and the noise normalisation;
* stationarity of the equilibrium state, the φ₂ → −φ₂ symmetry, fourth-order
  convergence of RK4, restart reproducibility;
* the hidden state after the T_q = 4 quench (slow test).

## Notes on the previous version

The first version of this repository used
the same equations but omitted the gradient term K̃ₐk² in M(k) (Eq. A32): the
stiffness entered as a k-independent constant r₀Kₐ. With that term restored
and the parameters of the paper (Γₓ = 0.4) the published dynamics is
recovered, including the delayed recovery of X.

## Layout

```
src/gl_rk4/
  model.py        Landau potential, Gaussian couplings, equilibrium and hidden state
  dynamics.py     k grid, temperature quench, equations of motion, RK4, trajectories
  plotting.py     Figs. 5, 12, 13
  __main__.py     command-line interface with npz restart files
examples/reproduce_figures.py
tests/
```

## License

MIT
