# Mini-ROM: Projection-Based Reduced-Order Modeling for Computational Mechanics

A small numerical simulation framework for exploring **projection-based Reduced-Order Modeling (ROM)** and its application to computational mechanics and CFD problems.

The main goal of this project is to investigate how a high-dimensional numerical model can be replaced by a much smaller reduced model while retaining the important physical behavior of the original system.

The current implementation focuses on **Proper Orthogonal Decomposition (POD) combined with Galerkin projection**, commonly referred to as a **POD-Galerkin ROM**.

---

## Why I Built This

Numerical simulations in computational mechanics and CFD can become expensive as the number of degrees of freedom increases.

A Full-Order Model (FOM) may require thousands or millions of unknowns, even when the actual physical solution evolves primarily within a much smaller subspace.

Reduced-Order Modeling takes advantage of this structure.

Instead of repeatedly solving the original high-dimensional system, the idea is to:

1. Solve the Full-Order Model and collect representative solutions.
2. Extract the dominant structures from those solutions.
3. Construct a low-dimensional basis using Proper Orthogonal Decomposition.
4. Project the governing equations onto this reduced space.
5. Solve the resulting reduced system.
6. Reconstruct the full solution when needed.
7. Compare the ROM against the original FOM in terms of accuracy and computational cost.

The project was built to help me understand this process from the numerical-method level rather than treating ROM as a black-box technique.

---

## The Main Idea

The overall workflow is:

```text
                Physical Problem
                       │
                       ▼
              Full-Order Model
                       │
                       ▼
                  Snapshots
                       │
                       ▼
                  POD / SVD
                       │
                       ▼
                Reduced Basis
                       │
                       ▼
              Galerkin Projection
                       │
                       ▼
              Reduced-Order Model
                       │
                       ▼
             Reconstructed Solution
                       │
             ┌─────────┼─────────┐
             ▼         ▼         ▼
          Accuracy   Runtime   Memory
```

For a system of the form

du/dt = f(u),

the full solution **u** ∈ ℝ^N is approximated using a reduced basis:

**u** ≈ Φ**a**,

where

Φ ∈ ℝ^(N×r), r ≪ N.

The reduced coordinates **a** therefore contain the essential information needed to describe the solution using far fewer variables.

The basis Φ is obtained using **Proper Orthogonal Decomposition (POD)** through Singular Value Decomposition (SVD), and the governing equations are then projected onto this reduced space using a Galerkin projection.

---

# Current Capabilities

The framework currently includes:

### Numerical methods

* Finite-difference discretization
* Runge-Kutta 4 (RK4)
* Backward Euler
* Semi-implicit time integration
* LU factorization
* Conjugate Gradient
* Direct and iterative solver comparisons

### Reduced-order modeling

* Snapshot collection
* POD using SVD
* Singular-value energy analysis
* Reduced-basis construction
* Galerkin projection
* Reduced-order time integration
* Full-order reconstruction
* FOM vs ROM error analysis

### Experiments

* 1D heat equation
* 1D nonlinear Burgers equation
* Simplified transient axisymmetric pipe-flow model
* Parameterized heat-equation ROM
* Interpolation to previously unseen parameter values
* Extrapolation experiments
* Runtime-vs-problem-size scaling benchmark

### Analysis

* Relative error
* Runtime comparison (with repeated-trial variance quantified, not single-run numbers)
* Memory measurements
* POD energy captured by different numbers of modes
* Visualization of FOM and ROM solutions
* Automated experiment result generation

---

# Problems Currently Implemented

## 1. Heat Equation

The heat equation is used as the primary linear test problem.

It provides a relatively simple environment for studying the fundamental POD-Galerkin workflow:

FOM → Snapshots → POD → Projection → ROM

For the current setup, the full-order model uses 500 spatial degrees of freedom. Using 10 modes gives a relative error on the order of 10⁻³, while reducing the state dimension from 500 variables to only 10 reduced variables.

**On runtime speedup:** a single timing measurement at one problem size turned out not to be a defensible number to report. Repeating the identical run 8 times at N=500 gave speedups ranging from 9.1x to 19.8x (mean 11.1x, stdev 3.6x) — at this scale, OS scheduling, BLAS threading, and cache effects dominate a single measurement.

What *is* defensible is the trend across problem size, using the median of 5 trials at each size:

| N | FOM runtime (median) | ROM runtime (median) | Speedup (median) |
|---|---|---|---|
| 100 | 12.0 ms | 7.2 ms | 1.7x |
| 500 | 74.9 ms | 7.6 ms | 9.9x |
| 1000 | 250.3 ms | 7.2 ms | 34.7x |
| 2000 | 1289.1 ms | 7.3 ms | 177.9x |
| 4000 | 6295.1 ms | 7.8 ms | 805.9x |

ROM runtime stays flat regardless of N (it depends only on r=10), while FOM runtime grows steeply. The honest claim isn't "the ROM is 10x faster" — it's that **ROM online cost is decoupled from problem size, so the speedup compounds as the full-order problem grows**, reaching ~806x by N=4000 in this benchmark. Reproducible via `examples/run_heat_scaling_benchmark.py`.

---

## 2. Burgers Equation

The 1D Burgers equation introduces a nonlinear problem:

∂u/∂t + u ∂u/∂x = ν ∂²u/∂x²

This problem is particularly useful because it exposes an important limitation of a basic POD-Galerkin approach.

The reduced model can represent the solution accurately with relatively few modes, but the nonlinear convective term is still evaluated using the original high-dimensional state.

Conceptually:

```text
Reduced state
     │
     ▼
Reconstruct full state
     │
     ▼
Evaluate nonlinear term
     │
     ▼
Project back to reduced space
```

As a result, reducing the number of state variables does not automatically produce the same reduction in computational cost — and unlike the heat equation, this limitation does not go away as N grows, since the nonlinear term evaluation is still O(N) every step regardless of r.

This experiment was one of the most useful parts of the project because it demonstrates an important point:

> **A low-dimensional representation does not necessarily produce a low-cost simulation if expensive nonlinear terms are still evaluated in the full space.**

This motivates the future implementation of **hyper-reduction techniques**, such as the Discrete Empirical Interpolation Method (DEIM).

---

## 3. Transient Pipe Flow

The project also includes a simplified transient axisymmetric pipe-flow model.

The numerical solution is validated against the analytical Poiseuille velocity profile.

The current implementation achieves a relative error on the order of 10⁻⁶ against the analytical solution for the validation case.

This model is intentionally simplified and should not be interpreted as a general-purpose CFD solver or a full Navier-Stokes implementation.

Its purpose is to provide a physically meaningful computational-mechanics example while keeping the numerical model small enough to study the ROM methodology.

---

# Parameterized Reduced-Order Modeling

One of the more advanced components of the project is a parameterized heat-equation experiment.

Instead of constructing the POD basis from a single simulation, snapshots are collected from multiple parameter values, for example:

α = 0.005, 0.010, 0.015, 0.020, 0.025

These simulations are combined to construct a common POD basis.

The resulting ROM can then be tested at parameter values that were **not included in the training simulations**.

```text
Training parameters
        │
        ├── 0.005
        ├── 0.010
        ├── 0.015
        ├── 0.020
        └── 0.025
                │
                ▼
          Snapshot matrix
                │
                ▼
             POD basis
                │
        ┌───────┴────────┐
        ▼                ▼
   α = 0.0175        α = 0.045
   interpolation     extrapolation
```

For the current heat-equation parameterization, the ROM performs well for both interpolation and the tested extrapolation cases — error does not measurably increase even at a test value 80x beyond the training range.

This result is interesting, but it should be interpreted in the context of the specific problem: the current parameter primarily changes the *rate* of the solution's evolution without dramatically changing its *shape*. A different physical parameter that changes the solution's structure more significantly (e.g. viscosity in Burgers, which controls shock sharpness) could produce very different — likely worse — extrapolation behavior.

---

# Validation

A major part of the project is validating the numerical models before using them as references for ROM experiments.

The current test suite includes checks for:

### ODE integration
The numerical solution is compared with the analytical solution of du/dt = -ku.

### Heat equation
The numerical solution is compared against the known steady-state solution.

### Pipe flow
The numerical velocity profile is compared against the analytical Poiseuille solution.

### Linear solvers
Different numerical solution methods are compared to verify consistency.

### POD
The ROM behavior is checked as the number of retained modes is increased.

The current test suite passes:

```text
6 passed
```

This validation step is important because the ROM should be compared against a trustworthy Full-Order Model.

---

# What I Have Learned From the Project

This project started as an attempt to understand how numerical simulation and model reduction could be combined, but it has become a broader exploration of computational mechanics.

Through the implementation, I have worked with:

* Numerical solutions of ODEs and PDEs
* Finite-difference discretization
* Time-integration methods
* Direct and iterative linear solvers
* Linear algebra and SVD
* Proper Orthogonal Decomposition
* Orthogonal projections
* Galerkin methods
* Reduced-order modeling
* Parameterized simulations
* Numerical validation
* Error analysis
* Computational performance benchmarking (and why naive single-run benchmarks are misleading)
* Nonlinear model reduction

More importantly, the project taught me that reducing the number of variables is only part of the problem.

For linear systems, dimensional reduction can lead to significant, N-dependent computational savings. For nonlinear systems, however, the expensive part of the calculation may remain in the original high-dimensional space regardless of reduction. And regardless of the system, a performance claim is only as good as the benchmark behind it — a single timing measurement at one problem size is not evidence, a scaling trend across sizes with repeated trials is.

---

# Current Limitations

This project is intentionally a small research-oriented numerical framework, not a replacement for commercial CFD or finite-element software.

Current limitations include:

* Small-scale numerical problems
* Primarily 1D models
* Finite-difference rather than general finite-element or finite-volume discretization
* Simplified pipe-flow physics
* Basic POD-Galerkin treatment of nonlinear terms
* Dense matrix operations in parts of the current implementation
* No hyper-reduction for nonlinear terms yet
* No machine-learning-based ROM
* The runtime-scaling benchmark exists only for the heat equation so far, not Burgers' or pipe flow

These limitations are deliberate. The goal is to understand the fundamental numerical and mathematical ideas first before moving toward larger and more complex models.

---

# Future Development

The next stages of the project will focus on improving the computational and scientific depth rather than simply adding more physical problems.

### 1. Extend rigorous benchmarking to Burgers' and pipe flow

The heat-equation runtime-vs-N scaling study is done (see above). The same methodology — repeated trials, median-based reporting, explicit noise quantification — should be extended to Burgers' equation and pipe flow, where the expected story is different (Burgers' speedup should NOT scale with N the way heat's does, due to the nonlinear term).

---

### 2. Sparse numerical operators

The current finite-difference implementation uses dense matrices for some operators.

Future versions will investigate sparse matrix representations so that larger problem sizes can be studied more realistically.

---

### 3. Hyper-reduction

The nonlinear Burgers experiment naturally motivates the next major ROM development:

**POD-Galerkin + DEIM**

The goal is to reduce the cost of evaluating nonlinear terms without requiring full-order calculations at every timestep.

The planned comparison is:

```text
              Burgers Equation
                     │
          ┌──────────┼──────────┐
          ▼          ▼          ▼
         FOM    POD-Galerkin   POD + DEIM
          │          │          │
          └──────────┼──────────┘
                     ▼
             Accuracy / Cost
```

---

### 4. More realistic computational mechanics problems

After establishing the numerical methodology on controlled problems, the framework can be extended toward more realistic engineering simulations.

One long-term direction is connecting the ROM workflow with external simulation tools and automated simulation pipelines.

---

# Project Structure

```text
mini-rom/
│
├── main.py
├── README.md
├── requirements.txt
│
├── examples/
│   ├── run_heat_pod.py
│   ├── run_burgers_pod.py
│   ├── run_pipe_flow_pod.py
│   ├── run_parameterized_heat_pod.py
│   └── run_heat_scaling_benchmark.py
│
├── src/
│   ├── physics/
│   ├── solvers/
│   ├── rom/
│   └── visualization/
│
├── experiments/
│   └── runner.py
│
├── tests/
│
├── docs/
│
└── results/
    └── writeup.md
```

The example scripts provide simple entry points, while the reusable numerical and ROM functionality is separated into dedicated modules.

---

# Installation

Clone the repository:

```bash
git clone <https://github.com/bishoy27-Amalak/mini-rom.git>
cd mini-rom
```

Install the required packages:

```bash
pip install -r requirements.txt
```

The project uses:

* Python
* NumPy
* SciPy
* Matplotlib
* pytest

---

# Running the Project

The main interface can be started with:

```bash
python main.py
```

Individual experiments can also be run from the `examples/` directory:

```bash
python examples/run_heat_pod.py
python examples/run_burgers_pod.py
python examples/run_pipe_flow_pod.py
python examples/run_parameterized_heat_pod.py
python examples/run_heat_scaling_benchmark.py    # runtime-vs-N benchmark
```

---

# Running the Tests

Run the complete test suite with:

```bash
pytest -q
```

The current test suite contains six validation tests covering numerical methods, analytical solutions, solvers, and ROM behavior.

---

# Project Status

The core POD-Galerkin framework is functional, and the current numerical models and experiments are validated at a small scale. A rigorous, noise-aware runtime scaling benchmark now exists for the heat equation.

The project is now moving from **implementation** toward **more rigorous computational experiments**, particularly extending the benchmarking methodology to the nonlinear and pipe-flow cases, and toward hyper-reduction.

The long-term goal is to use the framework as a foundation for exploring reduced-order modeling in increasingly realistic computational mechanics and CFD problems.

---

## Author

**Bishoy Abdelmalak**

Mechanical Engineering Student
Interested in Computational Mechanics, CFD, Robotics, and Scientific Computing.
