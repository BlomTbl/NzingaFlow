🇳🇱 [Nederlands](README_NL.md) &nbsp;|&nbsp; 🇬🇧 [English](README.md)
# NzingaFlow

**Lagrangian Transport Water Quality Simulator for EPANET Networks**

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/numpy-%E2%89%A51.24-orange)](https://numpy.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Version](https://img.shields.io/badge/version-1.3.1-informational)](CHANGELOG.md)

NzingaFlow simulates water quality in drinking water distribution networks using the **Lagrangian Transport Approach (LTA)**. Chemical species are transported as discrete segments carried along with the flow — eliminating the numerical diffusion inherent to Eulerian methods. All core calculations are fully vectorized with NumPy and optionally accelerated with Numba JIT compilation.

---

## Table of Contents

- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Architecture](#architecture)
- [API Reference](#api-reference)
  - [NzingaFlowSolver](#nzingaflowsolver)
  - [EPSRunner](#epsrunner)
  - [HydraulicModel](#hydraulicmodel)
  - [SegmentStore](#segmentstore)
  - [LTA Core Functions](#lta-core-functions)
  - [GeochemSolver & SpeciesMap](#geochemsolver--speciesmap)
    - [PhreeqSolutionMode](#phreeqsolutionmode-solution-number-mode)
  - [MsxReactionSystem](#msxreactionsystem)
  - [MsxSimulation & MsxNativeLib](#msxsimulation--msxnativelib)
  - [Stability Functions](#stability-functions)
  - [Hydraulics: extended-period run or snapshots](#hydraulics-extended-period-run-or-snapshots)
  - [Flow reversal dead band and external inflow](#flow-reversal-dead-band-and-external-inflow)
  - [merge\_segments](#merge_segments)
- [Advanced Usage](#advanced-usage)
- [Wall Reactions](#wall-reactions)
- [Getting reliable results](#getting-reliable-results)
- [FAQ](#faq)
- [Glossary](#glossary)

---

## Features

- **Vectorized LTA solver** — no Python loops over segments; all calculations via NumPy
- **Numba JIT kernels** — optional speed-up via `pip install numba` (about 4–9× per kernel, 1.4–1.9× for a full time step; see Performance Benchmarks)
- **Multi-species** — multiple species simultaneously in a single `C` matrix `(n_segments × n_species)`
- **Combined decay** — bulk and wall decay fused into one memory pass (`combined_decay_multi`)
- **Wall reactions** — two-film model per pipe with three-regime Sherwood correlation (v1.1.0)
- **Temperature correction** — Arrhenius/Hayduk-Laudie correction on D_mol and k_wall (v1.1.0)
- **Leakage modelling** — proportional volume loss per segment without contaminant ingress (v1.1.0)
- **MSX reaction system** — EPANET-MSX 2.0 compatible multi-species reaction layer (v1.1.0)
- **MSX native library bridge** — direct ctypes binding to `libepanetmsx` (EPANET-MSX 2.0); runs an existing `.msx` file unchanged through the official C solver; native libraries bundled for Linux/Windows (introduced in v1.2.0; functional with bundled binaries since v1.2.2)
- **Valves and pumps in transport** — PRV, PSV, PBV, TCV, FCV, GPV, PCV and pumps pass water (zero-length elements, crossed within the same time step); closed ones block. On by default (`include_valves=True`, `include_pumps=True`)
- **Tanks** — mass-conserving CSTR model with implicit Euler integration (unconditionally stable); tanks absorb arriving segments and release water to their outflow pipes as new segments. `FIFO` or `LIFO` in `[MIXING]` keeps the tank content as parcels instead (oldest or newest water leaves first); `2COMP` falls back to `MIXED` with a warning
- **Extended Period Simulation (EPS)** — follows EPANET's own extended-period simulation (`hydraulics='eps'`): tank levels carry over and controls switch as in EPANET; hydraulics are updated every `hyd_dt` and at EPANET's own moments
- **Full geochemistry** — optional PhreeqPython/PHREEQC integration
- **CFL stability check** — automatic warning and `recommended_dt()`
- **Mass balance tracking** — via `MassBalanceTracker` (opt-in)
- **Flow reversal** — detection and correct segment mirroring
- **Pre-allocated buffers** — zero heap allocations in the hot path
- **CSR pipe-index** — sorted pipe index in `SegmentStore`, built with a fast sort for (nearly) sorted stores (same order as `np.lexsort`); `merge_segments()` marks it dirty afterwards, so it is rebuilt on every merge

### Performance Benchmarks

| Operation | Scale | Without Numba | With Numba | Speed-up |
|---|---|---|---|---|
| `combined_decay_multi()` | 5,000 segs, 200 pipes, 2 species | ~58 µs | ~10 µs | 4–6× |
| `advect()` | 5,000 segs | ~16 µs | ~4 µs | ~4× |
| `node_mixing_multi()` | 5,000 segs, 150 nodes, 10% reach a node | ~52 µs | ~6 µs | 7–9× |
| `merge_segments()` | 5,000 segs, 200 pipes, 2 species, sorted store, nothing to merge | ~285 µs | ~185 µs | 1.5–1.6× |
| **Full time step** | 5,000 segs, 200-pipe chain, 2 species | **~350 µs** | **~235 µs** | **1.4–1.9×** |

Other scenarios: `node_mixing_multi()` with all segments reaching a node ~165 → ~22 µs; the chain `advect` + decay + exit + mixing ~158 → ~25 µs (6–7×); `merge_segments()` with everything mergeable ~1,410 → ~750 µs (1.7–1.9×); `merge_segments()` on a store in random order (worst case) ~630 → ~490 µs (1.1–1.3×); full time step on a dense 10×10 grid (181 pipes, every node splits) ~530 → ~370 µs (1.3–1.5×).

*Numba speeds up the individual kernels by about 4–9×, but `merge_segments()` and a full time step only by about 1.4–1.9×: what remains there is mostly NumPy copying and gathering around the Numba kernels and Python-level bookkeeping, which Numba does not speed up. The pipe sort in `merge_segments()` has a fast path for a (nearly) sorted store (about 30 µs instead of about 500 µs for `np.lexsort`) and gives exactly the same order. `combined_decay_multi()` is about 1.8× (NumPy) and about 2× (Numba, 1.3–2.8× between runs) faster than separate bulk and wall calls.*

*Measured with `benchmarks/bench_kernels.py` (median of three runs; kernels: median of 7 series; full time step: mean over 500 steps, including the merge step that runs every 10th step) on a shared cloud VM with 1 vCPU, Python 3.12, NumPy 2.4 and Numba 0.68. Absolute times varied by about ±30% between runs and by more than 1.5× between sessions on that VM; the speed-up factors are more stable. Run `python benchmarks/bench_kernels.py --compare` on your own hardware before quoting absolute numbers.*

---

## Installation

NzingaFlow and EPYnetDTD are private packages. You need read access to both GitHub repositories, via an SSH key or a token.

**Step 1 — EPYnetDTD (required, install first).** NzingaFlow needs `epynet >= 2.0` (with `epynet.solver`). That version is not on PyPI (PyPI only has `epynet <= 1.1`, which does not work), so install it from its private repository:

```bash
pip install "epynet @ git+ssh://git@github.com/<org>/epynet.git@v2.0.0"
python -c "import epynet.solver"   # must run without error
```

Without this step, `import nzingaflow` raises an ImportError with this explanation.

In CI or on a machine without an SSH key, use HTTPS with a token that can read the repository: `pip install "epynet @ git+https://<token>@github.com/<org>/epynet.git@v2.0.0"`. In your own project's `requirements.txt` or `pyproject.toml`, list the same direct reference (`epynet @ git+…@v2.0.0`) before `nzingaflow`; plain `epynet>=2.0` cannot be resolved from PyPI.

**Step 2 — NzingaFlow.**

### From a GitHub release (recommended)

Each release has a wheel for Linux x86-64 and one for Windows x86-64. Download the wheel with the GitHub CLI and install it:

```bash
gh release download vX.Y.Z --repo <org>/nzingaflow --pattern "*linux_x86_64.whl"
pip install ./nzingaflow-*-linux_x86_64.whl
```

On Windows, use `--pattern "*win_amd64.whl"` and install that file. There is no macOS wheel yet, because the EPANET-MSX libraries for macOS are not included (see `nzingaflow/lib/README.txt`). On macOS, install from source instead; the MSX bridge is then unavailable until you build the library yourself.

### From source

```bash
git clone git@github.com:<org>/nzingaflow.git
cd nzingaflow
pip install -e ".[dev]"
```

Optional extras: `[numba]` (JIT compilation), `[geochem]` (PhreeqPython), `[msx]` (SciPy, for the `rk45`/`radau` MSX solvers), `[pandas]` (`to_dataframe()`) and `[all]` (everything).

Checks that CI runs on every push (the same commands work locally):

```bash
ruff check nzingaflow tests benchmarks
ruff format --check nzingaflow tests benchmarks
mypy nzingaflow
pytest
```

> **Requirements:** Python ≥ 3.10, NumPy ≥ 1.24, epynet ≥ 2.0 (see step 1)

---

## Quick Start

### Simple simulation (single species)

```python
import numpy as np
from nzingaflow import NzingaFlowSolver, EPSRunner

# R1 is fed below via inject_schedule; switch off the automatic feed from
# [SOURCES] so R1 is not fed twice (see Automatic reservoir sources).
solver = NzingaFlowSolver("network.inp", n_species=1, auto_reservoir_sources=False)

# Optional: trigger Numba JIT compilation before the simulation (~1 s once)
solver.warmup_numba()

runner = EPSRunner(
    solver,
    qual_dt=5.0,        # water quality time step [s]
    hyd_dt=300.0,       # hydraulic update interval [s]
    duration=86400.0,   # total simulation duration [s]
)

results = runner.run(
    decay_k=np.array([0.0003]),              # bulk decay constant [1/s]
    inject_schedule={
        "R1": [(0, 86400, np.array([1.0]))]  # 1 mg/L for 24 hours
    },
    verbose=True,
)
# results.shape == (n_steps, node_count, 1)
df = runner.to_dataframe(results)   # pandas: rows = time [h], columns = nodes
```

### Multi-species

```python
solver = NzingaFlowSolver("network.inp", n_species=2, auto_reservoir_sources=False)  # R1 is fed via inject_schedule, so no automatic reservoir feed
solver.warmup_numba()   # optional: trigger JIT compilation before the simulation
runner = EPSRunner(solver, qual_dt=5.0, hyd_dt=300.0, duration=86400.0)

results = runner.run(
    decay_k=np.array([0.0003, 0.0]),         # chlorine decays; tracer is conservative
    inject_schedule={
        "R1": [(0, 86400, np.array([1.0, 100.0]))]
    },
)
# results[:, :, 0]  →  chlorine per node per time step
# results[:, :, 1]  →  tracer per node per time step
```

### With wall reactions

```python
n_pipes = len(solver.pipe_ids)
k_wall = np.full((n_pipes, 1), 1e-5)   # [m/s] — uniform across all pipes

solver = NzingaFlowSolver("network.inp", n_species=1, k_wall=k_wall)
solver.warmup_numba()   # optional: trigger JIT compilation before the simulation
```

### With temperature correction and leakage (new in v1.1.0)

```python
solver = NzingaFlowSolver(
    "network.inp",
    n_species=1,
    k_wall=np.full((n_pipes, 1), 1e-5),
    temperature=12.0,          # [°C] — activates Arrhenius/Hayduk-Laudie correction
    leakage_fraction=0.12,     # 12% pipe loss (typical for distribution networks)
)
solver.warmup_numba()   # optional: trigger JIT compilation before the simulation
```

### With MSX multi-species reactions (new in v1.1.0)

```python
from nzingaflow.msx import chloramine_decay_msx

rxn = chloramine_decay_msx(k_f=2.5e-4, k_ox=5e-5, solver='ros2')

solver = NzingaFlowSolver(
    "network.inp",
    n_species=len(rxn.bulk_species),  # 3: HOCl, NH3, NH2Cl
    geochem=rxn,
)
solver.warmup_numba()   # optional: trigger JIT compilation before the simulation
runner = EPSRunner(solver, qual_dt=5.0, hyd_dt=300.0, duration=86400.0)
results = runner.run(decay_k=np.zeros(3))
```

### With the EPANET-MSX native library bridge (new in v1.2.0; bundled binaries since v1.2.2)

Use this to run an existing `.msx` file unchanged through the official MSX C solver,
without rewriting reaction expressions in Python.

```python
from nzingaflow import MsxSimulation, run_msx

# Simplest usage: everything in one call
result = run_msx("network.inp", "network.msx")
df = result.to_dataframe("CL2", element="node")   # DataFrame: time [h] x node names

# More control via context manager
with MsxSimulation("network.inp", "network.msx") as sim:
    state = sim.load()
    print([s.name for s in state.bulk_species()])

    sim.update_initial_quality(node_values={"R1": {"CL2": 1.0}})
    sim.configure_source("R1", "CL2", kind="CONCEN", level=1.0)

    result = sim.run()

print(result.time_hours())                   # time axis [h]
print(result.node_concentrations("CL2"))     # array (T x N)
```

> Native library (`libepanetmsx`/`epanet2`) ships bundled in `nzingaflow/lib/` —
> Linux x86-64 and Windows x86-64 included. macOS is not (yet) built; build it
> yourself via EPANETMSX's own `CMakeLists.txt` (supports Linux/macOS/Windows).

### With geochemistry (PhreeqPython)

```python
from nzingaflow import NzingaFlowSolver, EPSRunner
from nzingaflow.geochemistry import full_water_chemistry

geo = full_water_chemistry()
solver = NzingaFlowSolver("network.inp", n_species=6, geochem=geo)
solver.warmup_numba()   # optional: trigger JIT compilation before the simulation
runner = EPSRunner(solver, qual_dt=10.0, hyd_dt=300.0, duration=86400.0)

# Species: [Cl2, pH, Alk, Ca, Fe, Mn]
results = runner.run(
    decay_k=np.zeros(6),
    inject_schedule={
        "R1": [(0, 86400, np.array([1.0, 7.5, 2.5, 60.0, 0.1, 0.05]))]
    },
)
```

---

## Architecture

### LTA Principle

Each time step `dt`, the solver executes the following phases:

```
1. Combined decay  C *= combined_exp[pipe]   where combined_exp[p,s] = exp(-(k_bulk[s] + k_wall_vol[p,s]) * dt)
2. Advection       x += v[pipe] * dt
3. Exit detection  x >= L[pipe]  →  segment leaves pipe
4. Node mixing     flow-weighted  →  node_C (n_nodes × n_species)
5. Tank model      MIXED: mass-conserving CSTR (implicit Euler), tank state (V, M) updated  →  node_C updated;
                   FIFO/LIFO: arriving segments join a parcel queue, outflow leaves from the front (FIFO) or back (LIFO)
6. Pipe routing    vectorized: through-nodes updated in one pass; splits in small loop;
                   distance travelled beyond the pipe end (overshoot) is carried as time across consecutive
                   through-nodes within the same step (a segment may cross several short pipes per step)
6b. Tank release   tank water enters the outflow pipes as new segments at x = 0  (volume = Q·dt, C = C_tank)
7. Merging         adjacent segs with |ΔC| < tol  →  merged (every merge_interval steps)
```

Steps 1–4 are executed by Numba JIT kernels when Numba is installed, with no intermediate array allocations.

### Module Overview

![Module dependencies of nzingaflow](nzingaflow/documentation/module-dependencies.svg)

*Solid arrows: imports in code (all inside functions, so they load lazily). Dashed arrows: an object you pass in, with no import (`EPSRunner(solver, ...)` and `NzingaFlowSolver(..., geochem=...)`). `parse_inp.py` is not imported by any module and is only used by tests. `scipy` and `pandas` are only needed for the `rk45`/`radau` solvers and `to_dataframe()`.*

| Module | Class / Function | Responsibility |
|---|---|---|
| `solver.py` | `NzingaFlowSolver` | Full LTA solver; integrates all components |
| `eps.py` | `EPSRunner` | EPS time loop, injection, progress reporting |
| `hydraulics.py` | `HydraulicModel` | EPANET coupling via epynet |
| `segments.py` | `SegmentStore` | Structure-of-Arrays storage + CSR pipe-index |
| `lta.py` | `combined_decay_multi`, `advect`, … | Vectorized core calculations with Numba JIT |
| `merging.py` | `merge_segments` | Parallel-reduction segment merging with Numba JIT |
| `stability.py` | `recommended_dt`, `MassBalanceTracker` | CFL check and mass balance |
| `geochemistry.py` | `GeochemSolver`, `SpeciesMap` | PhreeqPython integration |
| `msx.py` | `MsxReactionSystem` | Pure-Python MSX reaction layer: ODE solvers + expression parser (v1.1.0) |
| `msxlibrary.py` | `MsxSimulation`, `MsxNativeLib` | Direct ctypes bridge to `libepanetmsx` (EPANET-MSX 2.0); loads `.msx` files unchanged; native libs bundled (v1.2.2) |
| `units.py` | `length_to_m`, `volume_to_m3`, … | EPANET unit-system conversions (flow, diameter, velocity, pipe length, tank volume) and enums shared by `hydraulics.py`, `parse_inp.py` and `solver.py` |
| `network_sources.py` | `reservoir_sources`, `junction_sources`, `pattern_timing` | Reads reservoir and junction sources, their patterns and pattern timing from the loaded epynet network (replaces the former `inp_sources.py`) |
| `parse_inp.py` | `load_from_epynet`, `parse_inp` | Loads a network from epynet, or parses an `.inp` file directly (node/link types, EPANET unit conversions) |
| `locale_guard.py` | (import side effect) | Forces the C locale for every PHREEQC call so the decimal point is always `.`; imported once with the package |

### SegmentStore (Structure-of-Arrays)

```
pipe   [int32,   capacity]          pipe index per segment
x      [float64, capacity]          position along pipe [m]
C      [float64, capacity × n_sp]   concentrations per species
volume [float64, capacity]          segment volume [m³]
n                                   number of active segments
```

Pre-allocation avoids heap allocations during the simulation. Capacity overflow triggers automatic doubling with an `on_resize` callback that keeps all solver buffers in sync. A lazy CSR pipe-index (`build_csr()`) caches the sorted-by-pipe order used by `merge_segments`; the sort is skipped when the index is still valid.

---

## API Reference

### NzingaFlowSolver

```python
NzingaFlowSolver(
    inp_path:         str,
    n_species:        int   = 1,
    capacity:         int   = 200_000,
    k_wall:           ndarray | None = None,   # (n_pipes, n_species) or (n_species,) [m/s]
    D_mol:            float = 1.3e-9,          # molecular diffusivity [m²/s]
    nu:               float = 1e-6,            # kinematic viscosity [m²/s]
    track_mass:       bool  = False,
    geochem                 = None,            # GeochemSolver or MsxReactionSystem instance
    temperature:      float | None = None,     # water temperature [°C] (v1.1.0)
    leakage_fraction: float = 0.0,             # fractional pipe flow loss (v1.1.0)
    wall_mode:        str   = 'two_film',      # 'two_film' or 'direct' (v1.1.0)
    include_valves:   bool  = True,            # valves in transport topology (False was the default up to 1.3.1)
    skip_short_valves: bool = True,            # open short valves/pumps are crossed within the step
    cache_links:      bool  = False,           # cache link data in the hydraulic model
    reversal_deadband: float = 1e-5,           # flow-reversal dead band [m³/s], see below
    auto_reservoir_sources: bool = True,       # feed reservoirs from [SOURCES]/initial quality
    include_pumps:    bool  = True,            # pumps in transport topology
    hydraulics:       str   = 'eps',           # 'eps' (EPANET extended period) or 'snapshot'
    stagnant_flow:    float | None = None,     # [m³/s]; None = EPANET's Q_STAGNANT, 0 = off
)
```

**Parameters**

| Parameter | Type | Description |
|---|---|---|
| `inp_path` | `str` | Path to the EPANET `.inp` file |
| `n_species` | `int` | Number of chemical species to simulate |
| `capacity` | `int` | Initial SegmentStore capacity (auto-resize) |
| `k_wall` | `ndarray \| None` | Wall reaction rate [m/s]; `None` = no wall reactions |
| `D_mol` | `float` | Molecular diffusivity [m²/s] |
| `nu` | `float` | Kinematic viscosity [m²/s] |
| `track_mass` | `bool` | Enable mass balance tracking |
| `geochem` | `GeochemSolver \| MsxReactionSystem \| None` | Replaces first-order bulk decay with full geochemistry or MSX reactions |
| `temperature` | `float \| None` | Water temperature [°C]. Activates Arrhenius correction on D_mol (`Ea≈17 kJ/mol`) and θ=1.047 correction on k_wall (Rossman 2000). `None` = Rossman 1994-compatible (no correction). *(v1.1.0)* |
| `leakage_fraction` | `float` | Fraction of pipe flow lost as leakage (0.0–1.0). Each segment loses proportional volume per timestep; concentration remains constant. Typically 0.05–0.20 for distribution networks. *(v1.1.0)* |
| `wall_mode` | `str` | `'two_film'` (default): EPANET-compatible series resistance `k_eff = k_f·k_w/(k_f+k_w)`. `'direct'`: k_wall is already k_eff — use when k_wall comes from direct calibration rather than EPANET. *(v1.1.0)* |
| `include_valves` | `bool` | When `True` (default), valves (PRV, PSV, PBV, FCV, TCV, GPV, PCV) are included in the transport topology. With `False` transport stops at every valve: water that would pass a valve does not get through. `False` was the default up to 1.3.1. |
| `skip_short_valves` | `bool` | Open valves and running pumps shorter than the distance water travels in one step (`L < v·dt`) are crossed within the same step. Not at a split or a mixing node (two or more inflows): the water then waits one step and is mixed there. Closed valves and pumps block. |
| `include_pumps` | `bool` | When `True` (default), pumps are included in the transport topology as zero-length elements; a closed pump blocks. With `False` transport stops at every pump (the only behaviour up to 1.3.1). |
| `hydraulics` | `str` | `'eps'` (default): EPANET's extended-period simulation. `'snapshot'`: every time solved on its own from the initial conditions (up to 1.3.1); warns on networks with tanks or controls. See [Hydraulics](#hydraulics-extended-period-run-or-snapshots). |
| `stagnant_flow` | `float \| None` | Flow [m³/s] below which a link is stagnant (no transport, no weight in mixing). `None` = EPANET's value (≈ 3.15e-7 m³/s); `0` = off. |
| `cache_links` | `bool` | Cache link data in the hydraulic model (see `HydraulicModel`). Default `False`. |
| `reversal_deadband` | `float` | Flow-reversal dead band [m³/s]: pipes with a flow magnitude below this value keep their previous direction. Default `1e-5`; `0` disables it. See [Flow reversal dead band](#flow-reversal-dead-band-and-external-inflow). |
| `auto_reservoir_sources` | `bool` | When `True` (default), reservoirs with head > 0 are fed automatically from `[SOURCES]`. Set to `False` if you already feed reservoirs with `inject()`. See [Automatic reservoir sources](#automatic-reservoir-sources) |

**Methods**

| Method | Return type | Description |
|---|---|---|
| `step(dt, decay_k, merge_interval=10, merge_tol=1e-6, check_cfl=False, merge_span=1.0, merge_growth=2.0)` | `ndarray (node_count, n_species)` | Execute one water quality time step. `merge_growth`: also merge as soon as the segment count has grown by this factor since the last merge (`None` = off) |
| `update_hydraulics(simtime=0)` | `None` | Hydraulic state at `simtime` (with `hydraulics='eps'`: the EPANET period containing it); detects flow reversals and rebuilds routing caches. Inside the same period it changes nothing |
| `next_hydraulic_change()` | `float \| None` | End of the current EPANET hydraulic period [s] (`hydraulics='eps'`); `EPSRunner` updates the hydraulics there |
| `set_initial_quality(node_quality, simtime=0, dt=None)` | `None` | Fill every pipe with one segment carrying the concentrations of its upstream node (EPANET-MSX `[QUALITY]` style) and initialise tanks from their node concentration. With `track_mass=True` the initial mass is booked as injection. `dt` [s] (quality step) splits each pipe into segments of about v·dt so that the initial water arrives at the right times; without `dt` each pipe keeps one segment and a warning is issued. Call before `EPSRunner.run()` |
| `warmup_numba()` | `None` | Trigger Numba JIT compilation before the simulation (call once after init) |
| `inject(node_uid, C_vector, volume)` | `None` | Inject from a node, distributed proportionally over outgoing pipes |
| `inject_pipe(pipe_uid, C_vector, volume, x=0.0)` | `None` | Inject directly into a pipe at position `x` [m] |
| `booster_inject(node_uid, C_set, flow_frac=1.0)` | `None` | Fix concentration at a set value on outgoing pipes |
| `check_stability(dt, decay_k, warn=True)` | `dict` | CFL and reaction stability check; warns about CFL only with wall reactions (see FAQ) |
| `recommended_dt(decay_k)` | `float` | Maximum stable time step [s] |
| `mass_balance()` | `dict \| None` | Mass balance report incl. tank mass, leakage and the mixing correction (requires `track_mass=True`) |
| `geochem_report(C_vec)` | `dict` | LSI, saturation indices, pH (requires `geochem`) |

**Attributes**

| Attribute | Type | Description |
|---|---|---|
| `node_count` | `int` | Number of nodes |
| `n_species` | `int` | Number of species |
| `node_index` | `dict[str, int]` | Name → 0-based index |
| `pipe_index` | `dict[str, int]` | EPANET name → pipe index |
| `node_names` | `list[str]` | Node names in index order |
| `pipe_ids` | `list[str]` | Pipe names in index order |
| `pipe_length` | `ndarray (n_pipes,)` | Pipe lengths [m] |
| `pipe_area` | `ndarray (n_pipes,)` | Cross-sectional areas [m²] |
| `segments` | `SegmentStore` | Active segments |

---

### EPSRunner

```python
EPSRunner(
    solver:   NzingaFlowSolver,
    qual_dt:  float,   # water quality time step [s]
    hyd_dt:   float,   # hydraulic update interval [s]
    duration: float,   # total simulation duration [s]
)
```

With `hydraulics='eps'` the hydraulics are also updated at EPANET's own moments (tank full or empty, control switching), at the first quality step at or after that moment. `hyd_dt` smaller than EPANET's hydraulic step does no harm: an update inside the same period changes nothing.

#### `EPSRunner.run()`

```python
run(
    decay_k,                            # (n_species,) bulk [1/s]
    inject_schedule:  dict  = None,     # {node: [(t_start, t_end, C_vec), ...]}
    inject_fn:        callable = None,  # dynamic injection callback
    booster_schedule: dict  = None,     # {node: [(t_start, t_end, C_set), ...]}
    mass_schedule:    dict  = None,     # {node: [(t_start, t_end, mass_flux_vec), ...]} MASS source [mass/s]
    merge_interval:   int   = 10,
    merge_tol:        float = 1e-6,
    merge_rel_tol:    float = 0.0,      # relative merge tolerance (0 = off)
    check_cfl:        bool  = True,
    verbose:          bool  = False,
    record_every:     int   = 1,        # store every n-th quality step
    merge_span:       float | None = 1.0,  # None = no span limit
    merge_growth:     float | None = 2.0,  # merge when the segment count doubled (None = off)
    split_at_hydraulic_change: bool = True,  # split a step at a hydraulic change inside it
) -> ndarray  # shape: (n_steps // record_every, node_count, n_species)
```

**Segment growth: `merge_growth`.** On dense grids with many splits the segment count can grow by a factor per step faster than `merge_interval` keeps up with. With `merge_growth=2.0` the solver also merges as soon as the count has doubled since the last merge (floor: 1000 segments). On a 70×70 grid (4,901 nodes, 9,661 pipes, 4 h at 60 s) the maximum fell from 1.73 million to 45,000 segments and the run time from 53 s to 3–4 s, with unchanged results on Net1/2/3 and a real 228-node network.

**Sub-steps: `split_at_hydraulic_change`.** With `hydraulics='eps'` EPANET has its own moments (tank full/empty, controls). When one falls strictly inside a quality step, the step is split there: first to that moment, then `update_hydraulics()`, then the rest. At `qual_dt=300` this lowered the mean difference with EPANET on Net3 from 0.65 to 0.50.

**Memory: `record_every`.** By default `run()` stores the node concentrations after every quality step: `n_steps × node_count × n_species × 8` bytes. With a small `qual_dt` that is most of the memory (24 h at 10 s on a 27,000-node network: 1.9 GB). `record_every=int(3600 / qual_dt)` keeps only hourly values, and `time_axis()` follows. On that network the stored values were identical and the run time unchanged, and peak memory fell from 2081 MB to 334 MB. Steps that do not complete an interval are not stored.

**Quality time step and merging (one network).** On one network (26,893 nodes, 24 h, one CPU), a smaller `qual_dt` improved agreement with EPANET (run with a 60 s step) more than any merge setting. Mean error after 24 h:

| Merge settings | `qual_dt` | Run time | Error (mg/L) |
|---|---|---|---|
| defaults | 300 s | 190 s | 2.46 |
| defaults | 60 s | 274 s | 1.34 |
| defaults | 30 s | 429 s | 0.71 |
| `merge_rel_tol=0.005, merge_span=None, merge_interval=5` | 30 s | 187 s | 1.10 |
| same | 15 s | 271 s | 0.69 |
| same | 10 s | 313 s | 0.59 |

At the same step the defaults are more accurate and the relative merge is cheaper (about 40 to 55 % less time, 3 to 4 times fewer segments). At the same run time the relative merge with a smaller step was more accurate in the measured range. This is one network and one machine; the defaults are unchanged. See `benchmark_joure/RESULTATEN_EPYNET.md`.

**`inject_schedule` format**

```python
inject_schedule = {
    "R1": [
        (0,    3600,  np.array([1.0])),   # 1 mg/L for the first hour
        (3600, 86400, np.array([0.5])),   # 0.5 mg/L thereafter
    ]
}
```

**`inject_fn` callback**

```python
def my_injection(t: float, solver: NzingaFlowSolver):
    if t < 1800:
        solver.inject("R1", [1.0], volume=0.05)

results = runner.run(decay_k=..., inject_fn=my_injection)
```

> `inject_fn` takes precedence over `inject_schedule` when both are provided.

#### `EPSRunner.time_axis()`

```python
t_hours = runner.time_axis(unit="h")   # "s", "min", or "h"
```

`results[i]` is the state *after* quality step `i`, so it belongs to `t = (i + 1)·qual_dt`: the axis starts at `qual_dt`, not at 0. The number of steps is `floor(duration / qual_dt)`, computed with a small tolerance so float noise (`0.3 / 0.1 = 2.9999…`) does not drop a step.

#### `EPSRunner.to_dataframe()`

```python
df = runner.to_dataframe(results, species=0, nodes=None, unit="h")
```

A pandas DataFrame of one species: rows are `time_axis(unit)` (index name `tijd [h]`), columns are node names (all, or the ones in `nodes`). Pass the result of the latest `run()`. Requires pandas (`pip install nzingaflow[pandas]`).

---

### HydraulicModel

Low-level EPANET coupling via epynet. Normally instantiated internally by `NzingaFlowSolver`.

```python
HydraulicModel(inp_path: str, include_pumps: bool = False, include_valves: bool = False,
               cache_links: bool = False, reversal_deadband: float = 1e-5,
               mode: str = 'snapshot', stagnant_flow: float = 0.0)
```

| Method | Description |
|---|---|
| `solve(simtime=0)` | `mode='snapshot'`: steady state at `simtime` from the initial conditions; memoized. `mode='eps'`: moves EPANET's extended-period simulation on to the period containing `simtime` (an earlier time restarts at 0). Returns `True` if the state changed |
| `period()` | `(start, end)` [s] of the current hydraulic period (`mode='eps'`); `end` is EPANET's next moment, `None` at the end |
| `get_tank_volumes()` | Tank volumes [m³] at the start of the period, read right after solving |
| `get_closed_mask()` | Valves and pumps with status CLOSED, read right after solving |
| `get_pump_mask()` / `get_valve_mask()` | Which links are pumps / valves |
| `dynamic_elements()` | What makes a time depend on the previous ones, e.g. `['3 tank(s)', '6 control(s)']` |
| `close()` | Close the underlying EPANET hydraulic session (`EN_closeH`). Idempotent; a later `solve()` reopens it automatically |
| `get_topology()` | Returns `(pipe_start, pipe_end, pipe_length, pipe_area, node_count, pipe_ids, node_names)` — cached; `pipe_length` in m (converted from ft for US flow units) |
| `get_topology_with_reversal()` | Topology with pipe_start/end corrected for actual flow direction |
| `get_hydraulic_state()` | Returns `(flow [m³/s], velocity [m/s], reversed_mask)` — always SI units |
| `summary()` | Diagnostic overview of the network as a string |

**Session management**

`HydraulicModel` keeps its EPANET hydraulic session (`EN_openH`) open between `solve()` calls for performance. Call `close()` when done with the model (e.g. at the end of an EPS run), or use it as a context manager:

```python
with HydraulicModel("network.inp") as hm:
    hm.solve()
    ...
# hm.close() is called automatically
```

---

### SegmentStore

Structure-of-Arrays storage with fixed pre-allocation.

```python
SegmentStore(capacity: int = 100_000, n_species: int = 1)
```

| Attribute / Method | Description |
|---|---|
| `pipe[:n]` | `ndarray (capacity,) int32` — pipe index per segment |
| `x[:n]` | `ndarray (capacity,) float64` — position along pipe [m] |
| `C[:n]` | `ndarray (capacity, n_species) float64` — concentrations |
| `volume[:n]` | `ndarray (capacity,) float64` — segment volume [m³] |
| `n` | `int` — number of active segments |
| `add(pipe, x, volume, C_vector)` | Add a segment; auto-resize on capacity overflow |
| `remove(indices)` | Remove via swap-with-last in O(1) |
| `build_csr(n_pipes)` | Build or return cached CSR pipe-index `(pipe_order, pipe_ptr)` |
| `pipe_a`, `x_a`, `C_a`, `volume_a` | Properties returning views `[:n]` |
| `on_resize` | Callback `(new_capacity) → None`; called when capacity doubles |

---

### LTA Core Functions

All functions in `lta.py` are fully vectorized with NumPy and JIT-compiled with Numba when available.

```python
from nzingaflow.lta import (
    combined_decay_multi,   # bulk + wall decay fused in one pass  ← use this
    build_combined_exp,     # pre-compute combined decay factors
    bulk_first_order_multi, # bulk decay only
    wall_first_order_multi, # wall decay only
    compute_wall_k,
    advect,
    exit_detect,
    node_mixing_multi,
    tank_step_implicit,
    warmup_numba,           # trigger JIT compilation
    USE_NUMBA,              # True if Numba is available
)
```

| Function | Signature | Description |
|---|---|---|
| `build_combined_exp` | `(k_bulk, k_wall_vol, dt, n_pipes) → (n_pipes, n_species)` | Pre-compute `exp(-(k_bulk + k_wall_vol) * dt)`; call once per hydraulic update or dt change |
| `combined_decay_multi` | `(C, pipe, combined_exp, n=None) → None` | `C *= combined_exp[pipe]` in-place; one memory pass for both bulk and wall decay |
| `bulk_first_order_multi` | `(C, k_vec, dt, n=None) → None` | `C *= exp(-k_vec * dt)` in-place; broadcasts over all segments |
| `wall_first_order_multi` | `(C, pipe, k_wall, dt, n=None) → None` | Wall decay per segment in-place |
| `compute_wall_k` | `(diam, velocity, k_w, D_mol, nu, pipe_length=None, temperature=None) → (n_pipes, n_species) [1/s]` | Volumetric wall reaction rate via two-film model |
| `advect` | `(x, pipe, velocity, dt, n=None) → None` | `x += velocity[pipe] * dt` in-place |
| `exit_detect` | `(x, pipe, pipe_length, exit_mask, n=None) → int` | Fill `exit_mask` in-place; returns number of exiting segments |
| `node_mixing_multi` | `(exit_mask, pipe, C, flow, pipe_end, node_count, out=None, wC_buf=None, node_flow_buf=None, n=None) → ndarray` | Flow-weighted mixing; zero allocations when pre-allocated buffers are provided |
| `tank_step_implicit` | `(C_tank, Q_in, C_in, Q_out, V_tank, k_b, dt) → None` | CSTR implicit Euler in-place: `C_new = (C + Q_in·C_in/V·dt) / (1 + (Q_in/V + k_b)·dt)`. `Q_out` does not affect C (kept in the signature for compatibility); `V_tank` is clamped to ≥ 1e-9 m³. The solver's own tank step is a mass-conserving variant (see Architecture) |
| `warmup_numba` | `(n_species=1) → None` | Trigger JIT compilation; call once after creating the solver |

> **Performance tip:** use `combined_decay_multi` together with `build_combined_exp` instead of separate `bulk_first_order_multi` + `wall_first_order_multi` calls. This halves the number of memory passes over `C` and eliminates the per-step `exp()` computation.

---

### GeochemSolver & SpeciesMap

PhreeqPython integration that replaces first-order bulk decay with full PHREEQC geochemistry.

> Requires the `geochem` extra (see Installation), or `pip install phreeqpython`

#### SpeciesMap

```python
SpeciesMap(
    species_names: list[str],         # human-readable names
    phreeqc_names: list[str | None],  # PHREEQC element name; None = no coupling
    units:         list[str],         # "mg/L", "mol/L", "meq/L", "mmol/L"
    is_pH:         list[bool] = [],   # True if this species represents pH
)
```

Example:

```python
smap = SpeciesMap(
    species_names=["Cl2",  "pH",  "Alk"],
    phreeqc_names=["Cl",   None,  "Alk"],
    units        =["mg/L", "",    "meq/L"],
    is_pH        =[False,  True,  False],
)
```

Supported PHREEQC elements: `Cl`, `Ca`, `Mg`, `Na`, `K`, `Fe`, `Mn`, `N(5)` (NO₃), `N(3)` (NO₂), `N(-3)` (NH₄), `Alk`, `C(4)` (TIC/CO₂), `S(6)` (SO₄), `P` (phosphate).

**Units and PHREEQC.** PHREEQC works per kg of water. NzingaFlow therefore writes every concentration to PHREEQC per kg of water (`mg/L` becomes `mmol/kgw` through the molar mass table in `GeochemSolver._MOLAR_MASS`, `meq/L` becomes `meq/kgw`) and reads it back the same way, so a round trip through PHREEQC returns exactly what went in. In practice "mg/L" in the species vector is treated as mg per kg of water (about 0.03 to 0.3 % different from mg per litre of solution). Alkalinity is read back from PHREEQC's own `ALK`, which includes ion pairs and hydroxo complexes (for example with iron and manganese). Earlier versions converted per litre on the way in and per kg on the way out, which made water drift on every step (in one test 73 % alkalinity and 1.7 % calcium after 60 steps); see the changelog.

#### GeochemSolver

```python
GeochemSolver(
    species_map:         SpeciesMap,
    background_solution: dict | None = None,
    kinetics_script:     str  | None = None,   # PHREEQC KINETICS block
    equilibrium_phases:  dict | None = None,   # {phase: (SI_target, amount)}
    reaction_script:     str  | None = None,   # raw PHREEQC script (advanced)
    db_path:             str  | None = None,   # path to .dat database
    batch_size:          int  = 500,
    min_C_threshold:     float = 1e-9,
)
```

| Method | Description |
|---|---|
| `apply_geochemistry(store, dt, pipe_diam=None, pipe_vel=None)` | Replaces `combined_decay_multi()`; runs PHREEQC reactions per segment in batches |
| `apply_mixing(node_C, node_flow, dt)` | Chemical equilibrium after node mixing (pH correction) |
| `make_injection_solution(C_vector)` | Convert a concentration vector to a PHREEQC solution dict |
| `langelier_index(C_vec)` | Langelier Saturation Index for CaCO₃ (> 0 = scaling, < 0 = corrosive) |
| `saturation_indices(C_vec)` | Saturation indices for Calcite, Dolomite, Goethite, and others |
| `reset()` | Reset PHREEQC instance on simulation restart |

#### Pre-configured recipes

```python
from nzingaflow.geochemistry import chlorine_decay_geochem, full_water_chemistry

# Chlorine + pH (n_species=2)
geo = chlorine_decay_geochem(k_bulk_per_day=0.5)

# Chlorine, pH, alkalinity, calcium, iron, manganese (n_species=6)
geo = full_water_chemistry()
```

#### PhreeqSolutionMode (solution-number mode)

Alternative to `GeochemSolver`. Instead of storing concentrations as floats
in the C-matrix, each segment carries a PHREEQC solution number in a
parallel array (`sol_ids`); mixing goes through `pp.mix_solutions()`, which
is thermodynamically exact (correct pH buffering and carbonate equilibrium
after mixing two waters), instead of `GeochemSolver`'s linear concentration
mixing. Use it when exact pH after mixing matters, or when downstream code
needs direct PHREEQC solution objects (e.g. Victoria-style workflows).
About ~2× slower than `GeochemSolver`; PHREEQC memory grows with the number
of unique solutions, so call `garbage_collect()` yourself: `NzingaFlowSolver.step()` does not
run the automatic collection (`auto_gc_interval` only acts inside `apply_geochemistry()` when a `kinetics_fn`
is given). Pass solutions that you attach to segments yourself (e.g. an `inject()` source solution) in `keep`;
the water in FIFO/LIFO tanks is protected automatically. `MIXED` tanks release water with the background
solution; FIFO/LIFO tanks release the solution of the parcel that leaves.

```python
PhreeqSolutionMode(
    pp,                                 # shared phreeqpython.PhreeqPython instance
    auto_gc_interval:  int       = 100, # 0 = disabled
    background_number: int | None = None,  # fallback solution for new segments
)
```

| Method | Description |
|---|---|
| `fill(store, solution_number)` | Initialize all active segments with one copy each of the source solution |
| `apply_geochemistry(store, dt, kinetics_fn=None, pipe_diam=None, pipe_vel=None)` | Run `kinetics_fn(sol, dt) -> sol_out` for each active segment |
| `apply_mixing(node_C, node_flow, dt, node_inflows=None)` | Node mixing via `pp.mix_solutions()`. `node_inflows` (list per node of `(sol_num, fraction)` pairs) is required — `NzingaFlowSolver.step()` builds it automatically when `geochem` exposes `sol_ids`; without it this is a no-op |
| `new_segment_solution(node_idx)` | Solution number for a new segment leaving `node_idx`, from the last `apply_mixing()` |
| `on_segment_added(idx, sol_num=None)` | Register the solution number for a segment just added to the store at position `idx` |
| `mirror_removal(indices, n_before)` | Mirror `SegmentStore.remove()`'s swap-with-last on `sol_ids` — call with the same `indices` and the store's `n` *before* `remove()` |
| `copy_solution(sol_num)` | Independent PHREEQC copy of a solution — needed when one segment splits into several |
| `get_solution(store, seg_idx)` | PhreeqPython solution object for one segment |
| `get_conc(store, element, units='mg/L')` | Concentrations for all active segments as a NumPy array |
| `garbage_collect(store, keep=None)` | Remove PHREEQC solutions no longer referenced by any active segment. `keep` must hold solutions you attach to segments yourself; FIFO/LIFO tank parcels are protected automatically |
| `register_protected(provider)` | Register a callable that returns solution numbers `garbage_collect()` must keep (the solver does this for its tank parcels) |

Used via `NzingaFlowSolver(..., geochem=psm)`: `step()` recognises this mode
(by the presence of `sol_ids`) and handles the bookkeeping above
automatically — it builds `node_inflows` from the segments reaching each
node, and keeps `sol_ids` in sync when segments are removed at end nodes or
added at split points. One limitation: periodic segment merging
(`merge_segments`, every `merge_interval` steps) is skipped in this mode,
since it has no `sol_ids` remap hook and would otherwise silently
desynchronise the array.

```python
import phreeqpython
from nzingaflow.geochemistry import PhreeqSolutionMode
from nzingaflow.solver import NzingaFlowSolver

pp = phreeqpython.PhreeqPython()
bg = pp.add_solution({'temp': '15', 'pH': '7.5', 'units': 'mol/L',
                      'Ca': '1e-3', 'Cl': '2e-3', 'Alkalinity': '2.5e-3'})

psm = PhreeqSolutionMode(pp, background_number=bg.number)
solver = NzingaFlowSolver('network.inp', n_species=1, geochem=psm)
psm.fill(solver.segments, bg.number)

for _ in range(n_steps):
    solver.step(dt=5.0, decay_k=[0.0])   # apply_geochemistry + apply_mixing run internally

sol = psm.get_solution(solver.segments, seg_idx=42)
print(sol.pH, sol.total_element('Ca'))
```

---

### MsxReactionSystem

MSX-compatible multi-species reaction layer implementing the four EPANET-MSX 2.0 concepts: `RATE`, `EQUIL`, `FORMULA`, and surface species (`WALL`). Pass an `MsxReactionSystem` instance as the `geochem` argument to `NzingaFlowSolver`.

> Requires: no extra dependency (scipy is needed for the `rk45`/`radau` solvers: `pip install nzingaflow[msx]`)

```python
from nzingaflow.msx import MsxReactionSystem

rxn = MsxReactionSystem(
    bulk_species,          # list of bulk species names
    wall_species=[],       # list of wall-bound species names
    params={},             # {name: value} reaction parameters
    pipe_rates={},         # {species: expression} in pipes
    pipe_equil={},         # EQUIL expressions in pipes (optional)
    pipe_formulas={},      # {species: expression} derived variables
    tank_rates={},         # {species: expression} in tanks
    tank_formulas={},      # FORMULA expressions in tanks (optional)
    solver='rk4',          # 'euler', 'rk4', 'ros2' (stiff, no scipy), 'rk45', 'radau'
    rtol=1e-3,             # relative tolerance for adaptive solvers
    atol=1e-6,             # absolute tolerance for adaptive solvers
)
```

**Expression notation**

| Symbol | Description |
|---|---|
| Species name | Bulk concentration, e.g. `Cl2`, `NH3` |
| Parameter name | Scalar constant, e.g. `k1`, `BFmax` |
| `Av` | Pipe surface area per volume [m²/m³] = 4/D — automatically available |
| `t` | Simulated time [s] |

**Numerical solvers**

| Solver | Type | scipy needed | Recommended for |
|---|---|---|---|
| `euler` | Explicit, 1st order | No | Fast; non-stiff only |
| `rk4` | Explicit, 4th order | No | Default for most systems |
| `ros2` | Rosenbrock 2(1), adaptive | **No** | **Stiff systems** (chloramine, biofilm) |
| `rk45` | Adaptive RK45 | Yes | Non-stiff; variable step size |
| `radau` | Implicit Radau IIA | Yes | Stiff (legacy; use `ros2` instead) |

**Expression parser:** string expressions are compiled by a built-in tokenizer/evaluator based on EPANET-MSX `mathexpr.c` (Rossman/Shang/Uber — US EPA NRMRL). No sympy or eval() needed. Compile-time validation raises `ValueError` for unknown variable names.

**Wall species**

Wall species (e.g. biofilm `BF`) are bound to the pipe wall and do not move with the water. They couple to bulk species via `RATE` expressions using `Av`. Each segment carries its own wall concentration, initialised to zero.

```python
rxn = MsxReactionSystem(
    bulk_species = ['Cl2', 'NH3', 'NH2Cl'],
    wall_species = ['BF'],
    params       = {'k1': 1.5e-4, 'k2': 3e-3, 'k4': 0.01,
                    'k3': 1e-3, 'k5': 0.005, 'BFmax': 100.0},
    pipe_rates   = {
        'Cl2':   '-k1 * Cl2 * NH3 - k2 * Cl2 * BF * Av',
        'NH3':   '-k1 * Cl2 * NH3',
        'NH2Cl': 'k1 * Cl2 * NH3 - k3 * NH2Cl',
        'BF':    'k4 * NH2Cl * (BFmax - BF) - k5 * BF',
    },
    tank_rates   = {
        'Cl2':   '-k1 * Cl2 * NH3',
        'NH3':   '-k1 * Cl2 * NH3',
        'NH2Cl': 'k1 * Cl2 * NH3 - k3 * NH2Cl',
    },
    solver = 'rk4',
)
```

**Methods**

| Method | Description |
|---|---|
| `apply_geochemistry(store, dt, pipe_diam, pipe_vel)` | Integrate reactions for all segments; replaces `combined_decay_multi()` |
| `apply_mixing(node_C, node_flow, dt)` | Integrate tank reactions after node mixing |
| `get_wall_concentrations()` | Return current wall concentration array `(n_segments, n_wall_species)` |
| `set_wall_concentrations(C_wall)` | Override wall concentrations (e.g. for warm-start) |
| `set_pipe_param(pipe_idx, **kwargs)` | Override parameters for a single pipe |
| `reset()` | Reset wall concentrations to zero |

**Ready-made MSX models**

```python
from nzingaflow.msx import (
    chloramine_decay_msx,    # HOCl + NH3 → NH2Cl (Vikesland 2001); species: [HOCl, NH3, NH2Cl]
    chlorine_nom_msx,        # Cl2 + NOM bulk/wall; species: [Cl2, NOM]
    arsenic_oxidation_msx,   # AS3→AS5, wall adsorption (Zhang 2004); species: [AS3, AS5, NH2CL] + wall [AS5s]
)

rxn = chloramine_decay_msx(k_f=2.5e-4, k_ox=5e-5, solver='ros2')
rxn = chlorine_nom_msx(k_bulk=3e-4, k_wall=1e-5, solver='rk4')
rxn = arsenic_oxidation_msx(Ka=10.0, Kb=0.1, K1=5.0, K2=1.0, Smax=50.0, solver='radau')
```

---

### MsxSimulation & MsxNativeLib

Direct binding to the official EPANET-MSX C library via ctypes. Three layers on top of the `MSX_*` C API (EPANET-MSX 2.0).

> Native library (`libepanetmsx`/`epanet2`) ships bundled in `nzingaflow/lib/` —
> Linux x86-64 and Windows x86-64 included. For macOS: build it yourself via the
> `CMakeLists.txt` from [github.com/USEPA/EPANETMSX](https://github.com/USEPA/EPANETMSX)
> (supports Linux/macOS/Windows).

#### `MsxSimulation` — orchestrator (layer 3)

```python
MsxSimulation(
    inp_path:  str,           # path to the EPANET .inp file
    msx_path:  str,           # path to the EPANET-MSX .msx file
    lib_path:  str | None = None,  # explicit path to libepanetmsx; None = auto-detect
    strict:    bool = True,   # raise MsxError on non-zero return codes
)
```

**Methods**

| Method | Return type | Description |
|---|---|---|
| `load()` | `MsxNetworkState` | Open the MSX file and build a full network snapshot |
| `run(save_to_file=False, hyd_file=None)` | `MsxSimulationResult` | Run the full simulation; optionally from a previously saved hydraulics file |
| `update_initial_quality(node_values=None, link_values=None)` | `None` | Adjust initial concentrations before `run()`: `{name: {species: value}}` |
| `configure_source(node_name, species_name, kind, level, pattern_name=None)` | `None` | Configure a source; `kind` = `'CONCEN'`, `'MASS'`, `'SETPOINT'`, `'FLOWPACED'` or `'NOSOURCE'` |
| `update_constant(name, value)` | `None` | Change a named constant in the .msx file |
| `add_time_pattern(name, multipliers)` | `None` | Add a new time pattern with the given multipliers |
| `close()` | `None` | Close the library and free memory |

**Context manager**

```python
with MsxSimulation("network.inp", "network.msx") as sim:
    state = sim.load()
    result = sim.run()
# sim.close() is called automatically
```

#### `MsxSimulationResult`

```python
result.time_s                        # ndarray — timestamps [s]
result.time_hours()                  # ndarray — timestamps [h]
result.node_quality                  # ndarray (T, N, S) — node concentrations
result.link_quality                  # ndarray (T, L, S) — link concentrations
result.node_names                    # list[str]
result.link_names                    # list[str]
result.species                       # list[MsxSpecies]

result.node_concentrations("CL2")   # ndarray (T, N) — single species from node_quality
result.link_concentrations("CL2")   # ndarray (T, L) — single species from link_quality
result.to_dataframe("CL2", element="node")  # pandas DataFrame: index=time_h, columns=node names
```

#### `MsxNetworkState`

Snapshot of the network after `load()`. Contains species, constants, sources, and patterns.

```python
state.species               # list[MsxSpecies]
state.constants             # dict[str, float]
state.sources               # list[MsxSourceRecord]
state.node_initq            # ndarray (N, S) — initial node quality
state.link_initq            # ndarray (L, S) — initial link quality
state.patterns              # dict[int, list[float]]

state.species_by_name("CL2")   # → MsxSpecies
state.bulk_species()            # → list[MsxSpecies]
state.wall_species()            # → list[MsxSpecies]
```

#### `MsxNativeLib` — ctypes wrapper (layer 1)

For advanced use: direct access to all `MSX_*` C functions.

```python
from nzingaflow import MsxNativeLib

lib = MsxNativeLib(lib_path=None, strict=True)
lib.open("network.msx")
lib.solve_hydraulics()
lib.solve_quality()

n_sp = lib.object_count(3)               # ObjectType.SPECIES = 3
name = lib.object_id(3, 1)              # name of species 1
conc = lib.concentration(0, 1, 1)       # NODE=0, node 1, species 1

lib.set_constant(idx, value)
lib.set_initial_quality(obj_type, idx, sp_idx, value)
lib.set_source(node, species, type, level, pattern)
lib.close()
```

#### Which one: `msx.py` or `msxlibrary.py`?

| Situation | Recommended module |
|---|---|
| Writing reaction expressions yourself in Python | `msx.py` — `MsxReactionSystem` |
| Reusing an existing `.msx` file | `msxlibrary.py` — `MsxSimulation` |
| No native library available | `msx.py` (no dependency) |
| The MSX C solver should handle time integration | `msxlibrary.py` |
| Coupling with `NzingaFlowSolver` via `geochem=` | `msx.py` — `MsxReactionSystem` |
| Standalone MSX simulation without LTA | `msxlibrary.py` — `run_msx()` |

---

### Hydraulics: extended-period run or snapshots

`NzingaFlowSolver(hydraulics='eps')` (the default since this release) follows EPANET's own extended-period simulation. `update_hydraulics(t)` (and therefore `EPSRunner`) moves the EPANET clock on to the hydraulic period that contains `t`. Tank levels carry over and simple and rule-based controls switch exactly as in EPANET. EPANET inserts extra moments when a tank fills or empties or a control switches; `EPSRunner` updates the hydraulics at those moments too (`solver.next_hydraulic_change()`), in addition to every `hyd_dt`. A call inside the same period changes nothing, so the tank volume of the tank model is not reset. A time before the current period restarts the simulation at 0. A run longer than the duration in the `.inp` extends `EN_DURATION`; `close()` restores it.

`hydraulics='snapshot'` is the behaviour up to 1.3.1: every time is solved on its own as a steady state with the pattern start shifted to `t`. Every call starts again from the initial tank levels and link statuses of the `.inp`, and time-based controls are not shifted. That is exact for networks **without tanks and controls**. For other networks the solver warns, because the results are wrong: on Net3 (3 tanks, 2 pumps, 6 controls) a tracer then differed from EPANET by 60 mg/L on average for 40–100 mg/L sources.

Measured against EPANET (quality step 10 s, conservative tracer, NzingaFlow `qual_dt=60` s, mean absolute difference at the junctions, hours 6 to the end):

| Network | 1.3.1 (`include_valves=True`) | now | EPANET mean |
|---|---|---|---|
| Net1 (1 tank, 1 pump, 2 controls) | 0.49 | 0.0002 | 0.99 |
| Net2 (1 tank, source on a junction) | 0.027 | 0.002 | 0.56 |
| Net3 (3 tanks, 2 pumps, 6 controls) | 60.3 | 0.20 | 61.3 |
| FRL-10 (32 valves, no tanks) | 0.025 | 0.002 | 0.58 |

Links with `|Q|` below `stagnant_flow` (default EPANET's own threshold, 0.005 gpm ≈ 3.15e-7 m³/s) are treated as stagnant: no transport and no weight in node mixing, as in EPANET.

### Flow reversal dead band and external inflow

Pipes whose flow magnitude is below `reversal_deadband` [m³/s] keep their previous flow direction. Without this, nearly stagnant water flips direction every hydraulic step and the segments are mirrored each time. The default `1e-5` m³/s is the value that gave the best agreement with EPANET on `wst.inp`. Set `reversal_deadband=0` to restore the previous behaviour.

`merge_span` (argument of `step()`, default `1.0`) limits merging: adjacent segments are only merged when their position spread is at most `merge_span · v · dt`. Pass `None` to disable this check.

`set_source_quality(node_uid, C_vector)` sets the concentration of water entering a node through an external inflow (a junction with negative demand, for example `J7` in `pulse4.inp`). The default is 0. It applies to all steps until the next call. Reservoirs are not affected; see *Automatic reservoir sources* below.

### Automatic reservoir sources

By default (`auto_reservoir_sources=True`) the solver feeds every reservoir with a head above 0 automatically:

- With a `[SOURCES]` entry of type `CONCEN`, the reservoir water has concentration `strength × pattern(t)`.
- Without a source, the reservoir keeps its initial quality (from `set_initial_quality`), as EPANET does.
- The volume is the reservoir's outgoing flow × the quality time step. Reservoirs with head 0 are switched off and skipped.

### Junctions with negative demand

A junction with a negative demand is an external inflow. The inflowing water has the concentration of the junction's `[SOURCES]` entry (`CONCEN` × pattern), as in EPANET. A junction without a source delivers water with concentration 0 (or the value set with `set_source_quality`). A `CONCEN` source is applied only in steps where the junction's demand is negative. Other source types on a junction give a warning and are not applied automatically.

Other source types (`MASS`, `SETPOINT`, `FLOWPACED`) on an active reservoir raise a `NotImplementedError`; use `auto_reservoir_sources=False` and feed them with `inject()`.

If you already feed a reservoir with `inject()` (for example through `inject_schedule`), set `auto_reservoir_sources=False`. Otherwise the reservoir water is counted twice; `inject()` warns when it targets an automatically fed reservoir.

`set_mixed_pipes(mask)` treats the pipes in `mask` as fully mixed volumes (like a tank) instead of Lagrangian segments. This is **experimental**: it does not work well for pipes with real through-flow, because it can break the volume balance. Use it only for pipes that mostly contain stagnant water going back and forth.

### Stability Functions

```python
from nzingaflow import recommended_dt, check_dt
```

#### `recommended_dt()`

```python
recommended_dt(
    pipe_length:  ndarray,          # (n_pipes,) [m]
    velocity:     ndarray,          # (n_pipes,) [m/s]
    k_bulk:       ndarray,          # (n_species,) [1/s]
    k_wall_vol:   ndarray | None,   # (n_pipes, n_species) [1/s]
    safety:       float = 0.9,
    min_dt:       float = 0.1,
    max_dt:       float = 3600.0,
) -> float
```

Computes `min(dt_CFL, dt_rxn) × safety`, clamped between `min_dt` and `max_dt` (the lower clamp never exceeds the CFL limit), where:
- **CFL:** `dt_CFL = min(L / v)` over all pipes with `L > 0` (zero-length elements such as valves with `include_valves=True` and pumps are ignored; they would otherwise give `dt_CFL = 0`)
- **Reaction:** `dt_rxn = 0.1 / k_max` (10× safety margin)

#### `check_dt()` — returns a report dict

```python
report = solver.check_stability(dt=5.0, decay_k=np.array([0.001]))
# {
#   "cfl_ok":      bool,
#   "reaction_ok": bool,
#   "stable":      bool,
#   "dt_rec":      float,
#   "cfl_ratio":   float,   # dt / dt_CFL  (< 1 is safe)
#   "violations":  list[str],
# }
```

#### `MassBalanceTracker`

Enable with `track_mass=True`:

```python
solver = NzingaFlowSolver("network.inp", n_species=1, track_mass=True)
# ... run simulation ...
mb = solver.mass_balance()
# {
#   "injected":      ndarray,   # mass injected per species
#   "in_system":     ndarray,   # mass currently in segments
#   "in_tanks":      ndarray,   # mass currently stored in tanks
#   "bulk_decay":    ndarray,   # cumulative bulk decay loss
#   "wall_decay":    ndarray,   # cumulative wall decay loss
#   "outflow":       ndarray,   # mass that left via sink nodes and demand on other nodes
#   "leakage":       ndarray,   # mass lost through leakage (leakage_fraction)
#   "mixing":        ndarray,   # mass difference from flow-weighted node mixing (counts as input)
#   "accounted":     ndarray,   # in_system + in_tanks + decay + outflow + leakage
#   "balance_error": ndarray,   # |injected + mixing − accounted| / injected per species
#   "ok":            bool,      # True if error < 1%
# }
```

What is booked as *injected*: `inject()` / `inject_pipe()`, the initial mass from `set_initial_quality()`, mass changes caused by `booster_inject()` overwriting existing segments (`record_injection_mass()`), and the EPANET tank-volume reset at `update_hydraulics()`. Decay is measured exactly around the decay pass and split per segment into bulk and wall loss (`k_bulk / (k_bulk + k_wall)`); tank decay is booked as bulk decay. Callers that use `MassBalanceTracker.record_step()` directly without `decay_loss=` get the older estimate based on the previous step's mass.

---

### `merge_segments()`

```python
from nzingaflow import merge_segments

n_removed = merge_segments(
    store,               # SegmentStore
    tol=1e-6,            # concentration tolerance [mg/L]
    min_volume=1e-12,    # segments smaller than this are always removed [m³]
    n_pipes=0,           # pipe count for CSR index (0 = auto-detect)
)
```

Algorithm: iterative parallel reduction (O(n log n)); Numba JIT kernels with early-exit candidate detection. Called automatically by the solver every `merge_interval` steps.

---

## Advanced Usage

### Numba warmup

```python
solver = NzingaFlowSolver("network.inp", n_species=2)
solver.warmup_numba()   # ~1 s once; subsequent steps are fast

runner = EPSRunner(solver, qual_dt=5.0, hyd_dt=300.0, duration=86400.0)
results = runner.run(decay_k=np.array([0.001, 0.0]))
```

Or use the standalone function:

```python
from nzingaflow import warmup_numba, warmup_numba_merging, USE_NUMBA

print(f"Numba available: {USE_NUMBA}")
warmup_numba(n_species=2)
warmup_numba_merging(n_species=2)
```

### Time-varying injection with a callback

```python
def injection(t: float, solver: NzingaFlowSolver):
    """Inject only when flow at R1 exceeds 10 L/s."""
    flow, _ = solver._get_hydraulics()
    out_pipes = solver._node_outpipes[solver.node_index["R1"]]
    q_tot = sum(flow[p] for p in out_pipes)
    if q_tot > 0.01:
        solver.inject("R1", C_vector=[1.0], volume=q_tot * 5.0)

results = runner.run(decay_k=np.array([0.0003]), inject_fn=injection)
```

### Booster stations

```python
booster_schedule = {
    "B1": [(6*3600, 18*3600, np.array([0.8]))]  # 0.8 mg/L from hour 6 to 18
}

results = runner.run(
    decay_k=np.array([0.0003]),
    inject_schedule={"R1": [(0, 86400, np.array([1.0]))]},
    booster_schedule=booster_schedule,
)
```

### Determining the recommended time step

```python
solver = NzingaFlowSolver("network.inp", n_species=1)
dt_opt = solver.recommended_dt(decay_k=np.array([0.001]))
print(f"Recommended time step: {dt_opt:.1f} s")

runner = EPSRunner(solver, qual_dt=dt_opt, hyd_dt=300.0, duration=86400.0)
```

### Geochemical report

```python
C_sample = np.array([0.5, 7.8, 3.0, 75.0, 0.05, 0.02])
report = solver.geochem_report(C_sample)

print(f"pH:  {report['pH']:.2f}")
print(f"LSI: {report['lsi']:.3f}  (>0 = scaling, <0 = corrosive)")
for mineral, si in report['saturation_indices'].items():
    print(f"  {mineral}: SI = {si:.3f}")
```

### Mass balance verification

```python
solver = NzingaFlowSolver("network.inp", n_species=1, track_mass=True)
runner = EPSRunner(solver, qual_dt=5.0, hyd_dt=300.0, duration=3600.0)
results = runner.run(
    decay_k=np.array([0.001]),
    inject_schedule={"R1": [(0, 3600, np.array([1.0]))]},
)

mb = solver.mass_balance()
print(f"Injected:    {mb['injected'][0]:.4f} kg")
print(f"In system:   {mb['in_system'][0]:.4f} kg")
print(f"In tanks:    {mb['in_tanks'][0]:.4f} kg")
print(f"Bulk decay:  {mb['bulk_decay'][0]:.4f} kg")
print(f"Outflow:     {mb['outflow'][0]:.4f} kg")
print(f"Error:       {mb['balance_error'][0]*100:.3f}%  OK={mb['ok']}")
```

### Direct injection into a pipe

```python
solver.inject_pipe(
    pipe_uid="P100",
    C_vector=np.array([2.0]),
    volume=0.01,
    x=solver.pipe_length[solver.pipe_index["P100"]] / 2,  # midpoint of pipe
)
```

### Low-level: using combined decay directly

```python
from nzingaflow.lta import build_combined_exp, combined_decay_multi

# Build once per hydraulic update (or when dt changes)
cexp = build_combined_exp(
    k_bulk=np.array([0.001, 0.0]),
    k_wall_vol=solver._k_wall_vol,   # (n_pipes, n_species) [1/s]
    dt=5.0,
    n_pipes=len(solver.pipe_ids),
)

# Apply every time step — one memory pass, no exp() call
combined_decay_multi(solver.segments.C, solver.segments.pipe, cexp,
                     n=solver.segments.n)
```

---

## Wall Reactions

NzingaFlow implements the two-film model from Rossman (1994), extended in v1.1.0 with a three-regime Sherwood correlation, temperature dependence, and stagnation correction.

### Film transport model

```
Re    = v · D / ν
Sh    = 0.023 · Re^0.83 · Sc^(1/3)                                (turbulent, Re > 4000)
Sh    = (3.66³ + max(1.615·(Re·Sc·D/L)^(1/3) − 0.7, 0)³)^(1/3)  (laminar, Re < 2300)
Sh    = linear interpolation Sh_lam ↔ Sh_turb                     (transition, 2300 ≤ Re ≤ 4000)
k_f   = Sh · D_mol / D                       [m/s]   (convective film)
k_f   = max(k_f, 4·D_mol/D)  for Re < 10    [m/s]   (stagnation floor)
k_eff = k_f · k_w / (k_f + k_w)                  (series resistance, wall_mode='two_film')
k_vol = k_eff · 4 / D                    [1/s]    (cylinder A/V = 4/D)
```

**Changes from v1.0.0:** the previous hard threshold at Re=4000 caused a factor 1.5× error at night-time flows in DN100 pipes. The stagnation floor prevents underestimation at near-zero velocity.

### Temperature dependence (optional, v1.1.0)

Pass `temperature` [°C] to `NzingaFlowSolver` to activate:

```
D_mol(T) = D_mol_20 · exp(17000/R · (1/T₀ − 1/T))   [Hayduk & Laudie 1974]
k_wall(T) = k_wall · 1.047^(T−20)                    [Rossman 2000]
```

Effect on k_wall_vol: the factor depends on how the film and wall resistances compare. When the wall reaction is the limiting resistance (k_w ≪ k_f) it approaches θ_w^(T−20), i.e. 0.50× at 5 °C and 1.58× at 30 °C. For a worked example (D = 0.1 m, v = 0.05 m/s, L = 500 m, k_w = 1e-5 m/s), `compute_wall_k()` gives 0.69× at 5 °C and 1.25× at 30 °C.

### Specifying k_wall per pipe

```python
n_pipes = len(solver.pipe_ids)

# Uniform
k_wall = np.full((n_pipes, 1), 5e-6)   # [m/s]

# Variable per pipe (e.g. based on pipe material)
k_wall = np.zeros((n_pipes, 1))
k_wall[0:20] = 1e-5   # cast iron
k_wall[20:]  = 2e-6   # PVC

solver = NzingaFlowSolver("network.inp", n_species=1, k_wall=k_wall)

# 'direct' mode: k_wall is already the effective rate (no film resistance)
solver = NzingaFlowSolver("network.inp", n_species=1, k_wall=k_wall, wall_mode='direct')
```

> `k_wall = 0` disables wall reactions regardless of flow velocity.

## Getting reliable results

NzingaFlow is checked against EPANET's own quality solver (`tests/test_epanet_referentie.py`; Net1, Net2, Net3 and random networks with tanks, pumps and valves). These settings give results that agree with EPANET:

1. **Hydraulics:** keep the defaults `hydraulics='eps'`, `include_valves=True`, `include_pumps=True`. With `'snapshot'` tank levels, controls and pump switching within an hour are missed.
2. **Sources:** feed each reservoir once — either the automatic feed from `[SOURCES]`/initial quality (`auto_reservoir_sources=True`, default) or your own `inject()`/`inject_schedule` with `auto_reservoir_sources=False`, not both. Set the start state with `set_initial_quality()`, or from the INP.
3. **Quality step:** `qual_dt` of 30–60 s is accurate for typical distribution networks; 300 s still works (on Net3 the mean difference grows from 0.1 to 0.5, on a concentration range of 40–100) but sharp fronts smear out. With wall reactions, use `recommended_dt()`.
4. **Sub-steps:** keep `EPSRunner.run(split_at_hydraulic_change=True)` (default): a quality step that contains a hydraulic change (tank full/empty, control) is split at that moment.
5. **Long runs on large networks:** keep `merge_growth=2.0` (default). Segments are merged as soon as their number has doubled since the last merge, which keeps memory and run time bounded on dense grids.
6. **Check the mass balance:** construct the solver with `track_mass=True` and look at `solver.mass_balance()`: `balance_error` should be at rounding level and `|mixing| / injected` small (up to about 0.1 % in the tested networks).
7. **Compare where it matters:** compare the first hours with EPANET for one or two nodes (`EN_QUALSTEP` small, e.g. 10 s). Differences come from the start state, sources or `qual_dt`, not from the transport scheme.

Stagnant pipes: below `stagnant_flow` (default EPANET's `Q_STAGNANT` ≈ 3.2e-7 m³/s) a pipe counts as stagnant; the water stays in place and only reacts.

---

## FAQ

**Q: The simulation raises a time-step warning. What should I do?**

`qual_dt` larger than `L/v` of the shortest pipe (CFL) is *not* an instability for this solver: a segment runs through short pipes within one step (cascade, with the remaining travel time). The solver therefore only warns about CFL when wall reactions are active, because the wall decay of a step is charged to the pipe where the segment was at the start of that step. A step that is too large for the reaction rate always gives a warning. In both cases `solver.recommended_dt()` gives a safe step. For accuracy, see [Getting reliable results](#getting-reliable-results).

If you see *"A segment ran through more than 256 pipes in one time step"*, `qual_dt` is far too large for the network: choose a smaller step.

**Q: The mass balance error exceeds 1%. What are possible causes?**

- The time step is too large for the reaction rate (see the time-step warning)
- Geochemistry is active: non-linear reactions are not tracked by the linear mass balance
- You call `MassBalanceTracker.record_step()` yourself without `decay_loss=` — decay is then only estimated from the previous step's mass (the solver itself measures it exactly)
- `balance_error` is relative to the injected mass, including the initial mass from `set_initial_quality()`; a run that never injects anything reports 0
- Node mixing weighs the inflowing pipes by flow (as EPANET does), not by the volume of the segments that happen to arrive in that step. The resulting mass difference is booked separately as `mass_balance()["mixing"]` and counts as input, so `balance_error` closes to rounding error (~1e-14). In the tested networks `|mixing| / injected` stayed at or below about 0.1 % over 24–72 h. Weighting by arriving volume conserves mass by construction, but was tested and agrees far worse with EPANET (Net3: 13 instead of 0.1 mean absolute difference), so it is not offered

**Q: How do I get the best performance?**

1. Install the `numba` extra (see Installation), e.g. `pip install -e ".[numba]"` from source
2. Call `solver.warmup_numba()` once after creating the solver, before the simulation loop
3. Use `combined_decay_multi` + `build_combined_exp` instead of separate bulk/wall calls (done automatically by the solver)

**Q: How do I add a new PHREEQC element?**

```python
smap = SpeciesMap(
    species_names=["Cl2","pH","Alk","Ca","Fe","Mn","SO4"],
    phreeqc_names=["Cl", None,"Alk","Ca","Fe","Mn","S(6)"],
    units        =["mg/L","","meq/L","mg/L","mg/L","mg/L","mg/L"],
    is_pH        =[False,True,False,False,False,False,False],
)
```

**Q: When should I use MsxReactionSystem instead of GeochemSolver?**

Use `MsxReactionSystem` when your reactions can be expressed as ordinary differential equations (first- or higher-order kinetics, biofilm growth, chloramine decay). It is faster than PhreeqPython and requires no extra dependencies. Use `GeochemSolver` when you need full thermodynamic equilibrium, mineral dissolution/precipitation, or pH-buffering via PHREEQC.

**Q: When should I use MsxSimulation (msxlibrary) instead of MsxReactionSystem (msx.py)?**

Use `MsxSimulation` when you want to run an existing `.msx` file unchanged through the official EPANET-MSX C solver — useful when the reaction equations already live in a `.msx` file, or when you want to compare results against the reference MSX implementation. `MsxSimulation` works as a standalone simulator and does not couple with `NzingaFlowSolver`.

Use `MsxReactionSystem` when you want to define reactions in Python and couple them to the NzingaFlow Lagrangian solver via `geochem=rxn`. This requires no native library and is more flexible for parameter studies.

**Q: How do I model pipe leakage?**

Pass `leakage_fraction` to `NzingaFlowSolver`. A value of `0.12` means 12% of the pipe flow is lost. Each segment loses volume proportionally per timestep; concentrations are unchanged (conservative mixing model — no contaminant ingress from groundwater). Typical values for Dutch distribution networks are 0.05–0.20.

**Q: Are pumps simulated?**

Yes, since this release (`include_pumps=True`, default). A running pump passes water within the same time step (it has no length); a closed pump blocks. Up to 1.3.1 pumps were left out of the transport topology, so no water got past a pump: on Net1 and Net3, where all supply passes pumps, the network stayed at its initial quality.

**Q: Are valves included in the transport calculation?**

Yes, by default since this release (`include_valves=True`). All EPANET valve types (PRV, PSV, PBV, FCV, TCV, GPV, PCV) are zero-length elements that water crosses within the same time step; closed valves block. Up to 1.3.1 the default was `False`, which stops all transport at a valve; pass `include_valves=False` only to reproduce old results.

```python
solver = NzingaFlowSolver("network.inp")   # valves and pumps included
```

**Q: How do I interpret the Langelier Saturation Index (LSI)?**

| LSI | Meaning | Risk |
|---|---|---|
| > +0.5 | Strong CaCO₃ precipitation tendency | Scaling, blockage |
| 0 to +0.5 | Slight supersaturation | Protective calcium carbonate layer |
| −0.5 to 0 | Slight undersaturation | Low corrosion risk |
| < −0.5 | Strong undersaturation | Corrosion of metal pipes |

---

## Glossary

| Term | Description |
|---|---|
| **CFL** | Courant-Friedrichs-Lewy condition: stability requirement `dt ≤ L/v` for advection |
| **CSTR** | Continuously Stirred Tank Reactor: perfect mixing tank model |
| **CSR** | Compressed Sparse Row: index format used by `SegmentStore.build_csr()` to cache per-pipe segment order |
| **EPS** | Extended Period Simulation: time-varying simulation with periodically updated hydraulics |
| **LTA** | Lagrangian Transport Approach: transport described in the reference frame of the fluid |
| **LSI** | Langelier Saturation Index: measure of CaCO₃ saturation in water |
| **MSX** | Multi-Species eXtension: EPANET-MSX compatible reaction layer for arbitrary kinetic systems |
| **MSX native bridge** | Direct ctypes binding to `libepanetmsx`; implemented in `msxlibrary.py` |
| **PHREEQC** | Geochemical modelling software by the USGS |
| **SoA** | Structure of Arrays: memory layout where each property occupies a separate array |
| **`k_bulk`** | Bulk decay constant [1/s]: first-order decay in the water column |
| **`k_wall`** | Wall reaction rate [m/s]: chemical reaction at the inner pipe surface |
| **`combined_exp`** | Combined decay factor table `(n_pipes × n_species)` = `exp(-(k_bulk + k_wall_vol) × dt)`; pre-computed by `build_combined_exp()` |
| **`leakage_fraction`** | Fraction of pipe flow lost as leakage per timestep; segments shrink without concentration change |
| **`temperature`** | Water temperature [°C] used for Arrhenius/Hayduk-Laudie corrections on diffusivity and k_wall |
| **segment** | Lagrangian fluid parcel with fixed volume, position, and concentration vector |

---

## Changelog

### Unreleased

**Improvements after Review 2.** Splits are vectorised and segments are also merged when their number doubles (`merge_growth`), which makes dense grids more than ten times faster; a quality step is split at a hydraulic change inside it; the mass balance books the mixing correction and closes exactly; the CFL warning only appears with wall reactions; `EPSRunner.to_dataframe()`; reference tests against EPANET. See CHANGELOG.md.

**Review 2 — pumps and valves in transport, EPANET's extended-period run, demand withdrawal.** Pumps pass water (`include_pumps=True`), valves are included by default (`include_valves=True`), the hydraulics follow EPANET's extended-period simulation (`hydraulics='eps'`), demand leaves the network at every node, segments no longer shoot unmixed through mixing nodes or skip the mixing behind a valve, nodes behind skipped valve chains and reservoirs with a source report the right concentration. See CHANGELOG.md for details and the comparison with EPANET.

**Bugfix batch 2 — overshoot at pipe transitions, tank inflow, CFL, mass balance, EPS step count**

- `solver._handle_exits()`: the distance travelled beyond the pipe end is now carried into the next pipe as *time*; before, every pipe transit was rounded up to whole time steps (≈ dt/2 too long per pipe).
- **Tank source (new).** Tanks absorb arriving segments and release water to their outflow pipes as new segments (`x = 0`, `volume = Q·dt`, `C = C_tank`). The CSTR is mass-conserving with tank mass as state; `set_initial_quality()` initialises tanks; `mass_balance()` reports `in_tanks`. `_update_tanks()` no longer dilutes with C = 0 on steps without arriving segments.
- `solver._get_tank_volumes()`: tank volume converted from ft³ to m³ for US flow units (`units.volume_to_m3()`).
- `recommended_dt()` / `check_dt()`: zero-length elements are ignored (valves with `include_valves=True` gave `dt_CFL = 0`).
- `MassBalanceTracker`: leakage is booked (`leakage`, `record_leakage()`); `booster_inject()` overwrites are booked (`record_injection_mass()`); decay is measured exactly (`record_step(..., decay_loss=...)`); `set_initial_quality()` books the initial mass.
- `EPSRunner`: float-safe step count (`_n_steps()`, also used by `time_axis()`).

**Bugfix batch 1 — decay cache, pipe length (US units), tank CSTR, `time_axis`**

- `solver.step()`: the combined-decay cache is rebuilt on any change of `decay_k` (exact comparison instead of `atol=1e-8`, which ignored changes below ≈ 0.001/day).
- Pipe length converted from ft to m for US flow units in `hydraulics.get_topology()` and `parse_inp()` (`units.length_to_m()`).
- `lta.tank_step_implicit()`: the denominator uses `Q_in` instead of `Q_out`; an empty tank no longer gives `NaN`.
- `EPSRunner.time_axis()` starts at `qual_dt` instead of 0.

Details: see [CHANGELOG.md](CHANGELOG.md).

### 1.3.1

- **Bugfix — `PhreeqSolutionMode` is now actually wired into the simulation loop.** `step()` builds `node_inflows` itself, `sol_ids` is kept in sync on removal, split and injection, and segment merging is skipped in this mode (known limitation). New methods `on_segment_added()`, `mirror_removal()`, `copy_solution()`; usage examples corrected.

### 1.3.0

- **Hydraulics refactor + `units.py`.** `HydraulicModel` internals reworked around `Topology`/`HydraulicState` dataclasses, with a cached topology/pipe list and a read-once hydraulic snapshot after `solve()`. Public API unchanged except two additions: `close()` and context-manager support (`with HydraulicModel(...) as hm:`) for explicit EPANET session cleanup (`EN_closeH`).
- Replaced the internal hydraulic solver with a session-reusing implementation (`EN_openH()` stays open across `solve()` calls; `EN_INITFLOW` used for correct cold-start behaviour), improving EPS performance.
- New module `nzingaflow/units.py`: centralises EPANET unit-system conversions and enums (fixes AFD/MLD and diameter/velocity US↔SI conversion bugs), now shared by `hydraulics.py` and `parse_inp.py`.
- `parse_inp.py` updated to use typed node/link classes and the corrected unit conversions.
- **Bugfix** — `_get_tank_volumes()` used a non-existent attribute (`n.volume`); the swallowed `AttributeError` made every tank report the 1000 m³ fallback instead of the EPANET volume.
- New tests: `tests/gen_grid_network.py`; extended `tests/test_epynet_networks.py` with session-reuse/regression, tank-volume and memoization checks.

### 1.2.2

- **MSX native library bridge — bundled binaries + critical bugfixes.** `msxlibrary.py` (`MsxSimulation`/`MsxNativeLib`) was not actually functional since its introduction in 1.2.0: no native library was available on the system, and even with one present the bridge still failed due to several underlying bugs.
- Native binaries now ship in `nzingaflow/lib/`: `libepanetmsx.so`/`libepanet2_msx.so` (Linux x86-64) and `epanetmsx.dll`/`epanet2_msx.dll` (Windows x86-64), built from the official EPANET-MSX 2.0 source (github.com/USEPA/EPANETMSX). macOS not yet built — see `nzingaflow/lib/README.txt`.
- Fixed: `MSXstep` used `c_long` instead of `c_double` for its time parameters — an ABI mismatch against the MSX 2.0 C API (potentially memory-corrupting on Windows, silently wrong time values elsewhere).
- Fixed: `_epanet_open()` was a no-op; `ENopen()` was never called before `MSXopen()`, even though MSX depends on it for the shared network state (see the official CLI reference, `msxmain.c`). The EPANET network is now actually opened via a new `en_open()`/`en_close()` binding.
- Fixed: node/link counts and names went through `MSXgetcount`/`MSXgetID`, which don't support that object type (only SPECIES/CONSTANT/PARAMETER/PATTERN) — this raised `MSX error 515` everywhere. Rerouted through the correct EPANET-layer calls (`ENgetcount`, `ENgetnodeid`, `ENgetlinkid`, `ENgetnodeindex`, `ENgetlinkindex`), with a dedicated error translator (`ENgeterror`) since EN and MSX error codes use different numbering.
- Fixed — **library name collision with epynet**: the epanet2 library that `libepanetmsx` links against shared its name (and, on Linux, its SONAME) with epynet's own bundled epanet2 library. Running both in the same process (as NzingaFlow does, since it depends on epynet) made the dynamic linker/Windows loader silently resolve to the wrong, already-loaded copy. Fixed with a unique name (`libepanet2_msx.so` / `epanet2_msx.dll`) for the companion library.
- Docs: the earlier reference to EPANET-MSX **1.1** (the source of the `MSXstep` bug) has been corrected to **2.0** throughout.
- New `tests/test_msxlibrary.py`, run against the official arsenic oxidation example network (USEPA EPANETMSX Examples/), including regression tests for the bugs listed above.
- Backward compatible: `MsxSimulation`/`MsxNativeLib`'s public API is unchanged; this is a bugfix and bundling release only.

### 1.2.1

- **Valve support in transport topology** (`include_valves` parameter): all EPANET valve types (PRV, PSV, PBV, FCV, TCV, GPV, PCV) can now be included alongside pipes in the Lagrangian transport topology via `include_valves=True` on `HydraulicModel` and `NzingaFlowSolver`. Previously NzingaFlow always excluded valves, meaning no residence time/decay was computed across valve elements, and valves that were the sole connection between two network segments caused a topological disconnection. Default `False`; backward compatible.
- **Bugfix — `include_pumps=True` crashed on `diameter`**: `HydraulicModel.get_topology()` used `lnk.diameter` without a fallback, while epynet `Pump` objects have no `diameter` static property. Any network with a real pump raised an `AttributeError` as soon as `include_pumps=True` was used. Fixed with the same `getattr(..., 0.0)` fallback already used for valve length; pumps are now treated as zero-area elements.
- Regression tests for both points added in `tests/test_epynet_networks.py` (real EPANET `.inp` networks loaded via epynet, marked `requires_epynet`).

### 1.2.0

- **New module `nzingaflow/msxlibrary.py`** — direct ctypes binding to the official EPANET-MSX C library (`libepanetmsx.so` / `epanetmsx.dll`), with three layers: `MsxNativeLib` (thin ctypes wrapper), dataclasses `MsxNetworkState`/`MsxSpecies`/`MsxSourceRecord`/`MsxSimulationResult` (structured snapshots and time series), and `MsxSimulation` (high-level orchestrator with `load()`/`run()`, context manager, and write helpers `update_initial_quality`, `configure_source`, `update_constant`, `add_time_pattern`).
- **`run_msx(inp, msx)`** — full simulation in a single call.
- Use `msx.py` (`MsxReactionSystem`) for pure-Python reactions plugged in via `geochem=`; use `msxlibrary.py` (`MsxSimulation`) to run an existing `.msx` file unchanged through the official MSX C solver.
- Automatic library detection for Windows, Linux, and macOS.
- New exports in `nzingaflow/__init__.py`: `MsxNativeLib`, `MsxNetworkState`, `MsxSimulation`, `MsxSimulationResult`, `MsxSpecies`, `MsxSourceRecord`, `MsxError`, `run_msx`.
- Backward compatible: existing `MsxReactionSystem` code is unaffected.

### 1.1.0

- **Three-regime Sherwood correlation** in `compute_wall_k()`: laminar (Graetz + entry-length), transition (linear interpolation), turbulent (Dittus-Boelter). Eliminates factor 1.5× error at night-time flows in DN100 pipes.
- **Temperature correction** (`temperature=` parameter): Arrhenius correction on D_mol (Hayduk & Laudie 1974) and θ=1.047 correction on k_wall (Rossman 2000). Effect: depends on conditions; see the Wall Reactions section.
- **Stagnation floor** in `compute_wall_k()`: minimum film transport `k_f_min = 4·D_mol/D` for Re < 10.
- **Leakage modelling** (`leakage_fraction=` parameter): proportional volume loss per segment per timestep without contaminant ingress.
- **`wall_mode` parameter**: `'two_film'` (default, EPANET-compatible) or `'direct'` (k_wall already k_eff).
- **`MsxReactionSystem`** (`nzingaflow.msx`): EPANET-MSX 2.0 compatible reaction layer supporting `RATE`, `EQUIL`, `FORMULA`, and wall species. Five numerical solvers: `euler`, `rk4`, `ros2` (stiff, no scipy), `rk45`, `radau`.
- **Built-in expression parser** (based on EPANET-MSX `mathexpr.c`): no sympy or eval() required; compile-time validation.
- **ROS2 stiff solver** (based on EPANET-MSX `ros2.c`, Verwer et al. 1999): adaptive Rosenbrock 2(1) without scipy dependency.
- **Ready-made MSX models**: `chloramine_decay_msx`, `chlorine_nom_msx`, `arsenic_oxidation_msx`.
- All new parameters are backward-compatible with defaults that reproduce v1.0.0 behaviour.

### 1.0.0

- Initial release
- Vectorized LTA, multi-species, wall reactions, tanks, EPS
- GeochemSolver with PhreeqPython integration
- MassBalanceTracker, CFL stability check
- Parallel-reduction segment merging (O(n log n))
- Flow reversal detection and segment mirroring
- Numba JIT kernels for the hot-path kernels (about 4–9× per kernel; 1.4–1.9× for `merge_segments()` and a full time step)
- Combined bulk + wall decay in one memory pass (`combined_decay_multi` / `build_combined_exp`)
- Vectorized junction routing via `_node_type` / `_node_out0` cache (~734× vs Python loop)
- CSR pipe-index in `SegmentStore` (cached lexsort for `merge_segments`)
- Pre-allocated solver buffers; zero heap allocations in hot path
- `exit_detect()` as explicit pre-allocated function
- `warmup_numba()` / `warmup_numba_merging()` for predictable startup latency
- `on_resize` callback on `SegmentStore` to keep external buffers in sync
