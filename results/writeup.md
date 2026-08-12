# mini-rom — Results Write-Up

A small, transparent numerical framework for computational mechanics /
CFD-type problems, built to investigate one question: **how much can a
Proper Orthogonal Decomposition (POD)-based Reduced-Order Model reduce
computational cost, and at what accuracy cost?**

Three physics problems were implemented (1D heat equation, 1D Burgers'
equation, transient axisymmetric pipe flow), each validated against an
analytical or expected reference solution before being trusted as ground
truth for ROM comparisons. All numbers below come from the actual runs
in `results/` — regenerate with `python examples/run_*.py`.

## 1. Validation — is the Full-Order Model trustworthy?

Before any ROM claim is meaningful, the FOM itself has to be right.
`tests/test_validation.py` checks each solver against a known answer —
all six pass:

| Check | Result |
|---|---|
| RK4 vs. exact exponential decay (`du/dt=-ku`) | passes, < 1e-6 relative error |
| Heat equation vs. analytical linear steady state | passes, < 1e-3 relative error |
| Pipe flow vs. analytical Poiseuille profile | **1.15e-06** relative error |
| `pde.py` operator vs. `heat.py`'s own construction | bit-for-bit identical |
| Three `linear.py` solve methods (direct / LU / CG) | agree with each other |
| ROM error decreases monotonically as modes increase | passes |

## 2. Single-parameter ROM — accuracy vs. speed

For each problem: solve the FOM once, build a POD basis from its own
snapshots, then reconstruct with increasing numbers of modes `r`. This
answers "how compressible is this problem's solution?" — not yet
whether the ROM generalizes to a new case (that's section 3).

| Problem | N (FOM DOF) | r=10 relative error | Energy captured at r=10 |
|---|---|---|---|
| Heat equation | 500 | 3.07e-03 | 100.0000% |
| Burgers' equation | 300 | 7.87e-04 | 99.99995% |
| Pipe flow | 200 | 1.18e-10 | 100.0000% |

Speedup numbers are addressed separately in section 2b below — a
single-run timing ratio at one problem size turned out not to be a
defensible number, and the reason why is itself informative.

**Heat equation** behaves exactly as the theory predicts: 10 of 500
degrees of freedom already capture 100% of the snapshot energy.

**Burgers' equation** converges to an even lower error at r=10 (7.9e-4).
The nonlinear convective term `u·∂u/∂x` is evaluated at full N size every
time step regardless of how small the reduced basis is
(`rom/projection.py`'s `project_nonlinear_term` reconstructs to full
space, evaluates the physics, then projects back down) — so unlike heat
and pipe flow, its speedup does *not* scale with N the way section 2b
shows for the linear case. Closing this gap is a known, well-documented
ROM technique (hyper-reduction / DEIM) that the project notes explicitly
flag as future work, not something missed here.

**Pipe flow** converges almost immediately — error near machine
precision (1.18e-10) at r=10. This reflects the physics: relaxation from
rest toward a single steady profile is a much lower-dimensional process
than a boundary-driven diffusion field or a shock-forming convective
flow.

## 2b. Runtime speedup — why a single number isn't reported, and what is

An early version of this write-up reported "~10x faster" for the heat
equation based on one run at N=500. That number is not wrong, but it's
not defensible either — rerunning the *identical* code, on the *same*
problem, back to back, gives:

```
8 repeated trials at N=500, r=10:
speedup range: 9.1x - 19.8x  (mean 11.1x, stdev 3.6x)
```

At this problem scale, a single FOM solve takes tens of milliseconds —
short enough that OS scheduling, BLAS threading behavior, and cache
effects change the measured ratio by roughly 2x run to run. Reporting
one of those numbers as "the" speedup would be reporting noise.

What **is** defensible is the trend across problem size, using the
median of 5 trials at each size rather than a single run
(`examples/run_heat_scaling_benchmark.py`, reproducible):

| N | FOM runtime (median) | ROM runtime (median) | Speedup (median) | Relative error |
|---|---|---|---|---|
| 100 | 12.0 ms | 7.2 ms | 1.7x | 1.06e-03 |
| 250 | 22.0 ms | 7.9 ms | 2.8x | 2.50e-03 |
| 500 | 74.9 ms | 7.6 ms | 9.9x | 3.07e-03 |
| 1000 | 250.3 ms | 7.2 ms | 34.7x | 3.34e-03 |
| 2000 | 1289.1 ms | 7.3 ms | 177.9x | 3.46e-03 |
| 4000 | 6295.1 ms | 7.8 ms | 805.9x | 3.53e-03 |

(see `results/heat_scaling_benchmark.png` for the same data plotted)

**The mechanism, not just the numbers:** ROM runtime stays flat at
~7-8ms regardless of N, because its cost is governed by r=10 (fixed),
not by N. FOM runtime grows steeply with N (dense backward-Euler solve,
roughly cubic in N per factorization). So the honest claim isn't "the
ROM is 10x faster" — it's **"ROM online cost is decoupled from problem
size, so the speedup compounds as the full-order problem grows, and
in the current benchmark reaches ~800x by N=4000."** That's a stronger
and more defensible statement than the single-run number it replaces,
because it's backed by a trend with a clear physical reason behind it,
not one measurement.

## 3. Parameterized ROM — does it generalize to an unseen case?

This is the project's central research question, stated in the original
plan as: *"Can a reduced model constructed from previous simulations
accurately predict a new case?"*

**Setup:** the heat-equation POD basis was trained on five diffusivity
values, α ∈ {0.005, 0.010, 0.015, 0.020, 0.025}, pooling all their
snapshots into one matrix before computing the basis. The basis was then
tested on diffusivities it never saw during training, by projecting each
unseen case's own operator onto the *training* basis.

| Test case | α (training range: [0.005, 0.025]) | r=20 relative error |
|---|---|---|
| Interpolation | 0.0175 (inside range) | 5.09e-04 |
| Extrapolation | 0.045 (1.8x beyond range) | 4.53e-04 |

The extrapolated case was *not* meaningfully worse than the interpolated
one, which prompted a follow-up check pushing the test parameter much
further out:

| α | Distance beyond training range | r=20 relative error |
|---|---|---|
| 0.0175 | in-range | 5.09e-04 |
| 0.045 | 1.8x | 4.53e-04 |
| 0.1 | 4.0x | 4.32e-04 |
| 0.5 | 20x | 4.20e-04 |
| 2.0 | 80x | 4.18e-04 |

**Error does not grow even 80x beyond the training range.** The
explanation is physical, not a fluke: diffusivity mainly controls *how
fast* the temperature field approaches the same family of shapes — the
initial condition, the intermediate transient profiles, and the linear
steady-state profile — rather than changing the *shape* itself. Since
the training runs (at various speeds) already traced out that shared
family of shapes, the POD basis spans it regardless of how fast a new
case moves through it. This is a genuine, useful finding: for this
problem, **the parameter's effect on solution shape is well captured by
a basis trained on a modest sweep, even far outside that sweep's range**
— though this should not be assumed to hold for every parameter or every
problem (e.g. a parameter that changes the solution's qualitative shape,
like Burgers' shock formation, would likely extrapolate far worse).

## 4. What this does and doesn't claim

Per the project's own guidance on presentation: this is not "a mini
Abaqus," and no claim here is made without a number behind it.

**Supported claims, with evidence:**
- The heat equation's diffusion field compresses to under 2% of its
  original dimension (10/500) while staying under 0.31% relative error.
- ROM online runtime is decoupled from problem size N (flat at ~7-8ms
  across N=100 to N=4000, since it depends on r=10, not N), while FOM
  runtime grows steeply with N — so the resulting speedup compounds with
  problem size, measured up to ~806x (median of 5 trials) at N=4000, per
  section 2b.
- A ROM trained on a modest parameter sweep of the heat equation
  generalized to a test point 80x outside that sweep's range without
  measurable accuracy loss.
- Pipe flow's transient FOM matches the analytical Poiseuille solution
  to ~1e-6 relative error, validating the solver independent of any ROM
  claim.

**Not claimed:**
- Any single fixed "Nx faster" number — single-run timing at small
  problem sizes varied 9.1x-19.8x across identical repeated trials (see
  section 2b), so only the median-of-several-trials scaling trend is
  reported, not any individual measurement.
- That the N-scaling result generalizes to Burgers' or pipe flow — only
  the heat equation (linear, dense backward-Euler FOM) was benchmarked
  this way. Burgers' speedup is structurally limited regardless of N,
  for the algorithmic reason given in section 2.
- That the parameterized-ROM result generalizes to Burgers' or pipe
  flow's parameter spaces — only the heat equation was tested
  parametrically.
- That the extrapolation result would hold for a parameter that changes
  solution *shape* rather than just *rate* (viscosity in Burgers, which
  controls shock sharpness, is a plausible case where it would not).
- Any claim about 2D/3D CFD, real pipe geometries, or Abaqus-scale
  problems — all three physics cases here are 1D reductions, by design.

## 5. Roadmap status

| Phase | Status |
|---|---|
| v0.1 — FOM infrastructure, heat equation, POD | done, validated |
| v0.2 — parameterized PDE, unseen-parameter testing | done for heat equation (section 3) |
| v0.3 — Burgers' equation, nonlinear ROM | done — see the hyper-reduction caveat above |
| v0.4 — pipe flow (simplified) | done — 1D-radial, length-uniform simplification |
| v0.5 — Abaqus-driven snapshot generation | not started |
| Rigorous runtime-vs-N scaling benchmark | done for heat equation (section 2b) |

## 6. How to reproduce

```bash
pip install -r requirements.txt
pytest tests/                                   # validation suite
python examples/run_heat_pod.py                 # single-parameter, heat
python examples/run_burgers_pod.py               # single-parameter, Burgers
python examples/run_pipe_flow_pod.py             # single-parameter, pipe flow
python examples/run_parameterized_heat_pod.py    # parameterized ROM (section 3)
python examples/run_heat_scaling_benchmark.py    # runtime-vs-N benchmark (section 2b)
python main.py                                   # interactive version of any of the above
```
