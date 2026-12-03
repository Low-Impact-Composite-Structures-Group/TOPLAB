# Thermomechanical OPtimisation LAB (TOPLAB)

TOPLAB is a modular analysis tool for the design of composite hydrogen storage tanks for aviation, capable of capturing interactions between tanks and other fuel system components.

This repository hosts the official implementation accompanying the paper:

> *"A thermomechanical model of on-board multi-state hydrogen fuel systems in aviation"*
> Proceedings of the 2nd Vienna Aviation Days 2025.

## Repository Scope

TOPLAB is the **library**. All runnable analyses and optimisation studies have
moved to the companion repository **toplab-apps** (private). This repository
provides the installable `toplab` Python package and a set of worked examples
in `examples/`.

The main package lives under `toplab/`.

## Installation

TOPLAB is a standard Python package. Install it in editable mode with pip:

```bash
pip install -e .
```

After installation, `import toplab` resolves from anywhere in the active
environment without any `sys.path` manipulation.

## Environment Setup

The repository includes a micromamba / conda environment definition at `hython.yaml`.

Create the environment from the repository root with:

```bash
micromamba env create -f hython.yaml
micromamba activate hython
```

If the environment already exists and you want to sync it to the current dependency set:

```bash
micromamba env update -f hython.yaml --prune
micromamba activate hython
```

Equivalent conda commands also work:

```bash
conda env create -f hython.yaml
conda activate hython
```

After activation, a quick sanity check is:

```bash
python -c "import yaml, seaborn, CoolProp, numpy, scipy, matplotlib, pytest"
```

For workflows that generate PGF figures or build the LaTeX documentation, the same environment also carries the required TeX tooling (`pdflatex` via `texlive-core` and `latexmk`). You can verify that with:

```bash
which pdflatex
which latexmk
```

The aft-placement 3-D PGF export uses `pdflatex` and the LaTeX document's
fonts rather than requiring Matplotlib's fonts to be installed system-wide.
These settings are scoped to that export and do not change other plots.
Checking `which pdflatex` alone does not establish that the TeX installation
is functional. If the export reports a missing `pdflatex.fmt` or
`mktexlsr.pl`, repair the TeX installation selected by `PATH` or put a
working TeX installation first on `PATH`. For example, on macOS with a
working MacPorts TeX installation, after activating `hython` run the analysis
with:

```bash
PATH="/opt/local/bin:$PATH" python path/to/analysis_driver.py
```

An unsuccessful export can leave an incomplete `.pgf` file; regenerate it
after correcting the TeX installation.

The audited environment definition includes runtime, plotting, test, and documentation dependencies used across the repository, including plotting support (`seaborn`), YAML parsing (`pyyaml`), and LaTeX tooling for PGF/document builds.

## Tests

From the repository root, run the default suite with:

```bash
python -m pytest
```

The long-running RC circuit validation directory is excluded from automatic discovery.
Run it explicitly when needed (or specify an individual file or test):

```bash
python -m pytest test/rc_circuit_validation
```

## Equal-circle packing

The standalone script below finds a large common radius for equal circles inside
an outer circle. `epsilon` is the minimum clearance between every pair and from
the outer boundary; all dimensions are in metres.

```bash
python toplab/packaging/circle_packing.py --diameter 2.16 --count 5 --epsilon 0.05
```

Use `--save packing.png --no-show` to save a plot without opening a window;
`--restarts` and `--seed` control the reproducible multistart numerical search.
The best feasible result found is reported, not a proof of global optimality.
If the search finds no positive-radius feasible arrangement, it exits with an
error rather than claiming that the geometry is necessarily impossible.

## Aft-fuselage tank packaging: method and limitations

The aft-placement implementation in `toplab/packaging/aft_placement.py` is a
**pragmatic, provisional heuristic**, not a general-purpose packing solver.
Its growing collection of layout-specific starting guesses is a workaround for
the limitations of its local search. In particular, adding another special-case
seed whenever a layout is missed is a hacky approach and is not a sustainable
substitute for a general formulation.

The current method represents each tank as a rigid capsule (a sphere is a
capsule with zero cylindrical length) within a piecewise axisymmetric fuselage.
Tank centres are searched in Cartesian coordinates; tank axes follow the local
fuselage centreline tangent rather than being freely oriented. A deterministic
collection of axial, lateral, staggered, and geometry-specific starts is tried.
For each start, a coordinate-descent search moves one tank at a time and accepts
only moves that reduce that tank's current constraint violation. The first
placement found to be feasible at the requested sampling resolution is returned.

Tank-to-tank surface gaps use capsule axis-segment distances. Fuselage
containment is checked on a sampled tank surface, using radial cross-section
clearance and explicit axial end-plane clearance; it is not an exact continuous
surface or shortest-distance clearance certificate. Sampling resolution, step
size, iteration limits and the available starts can therefore affect the result.
Additional, finer-resolution checks are advisable when reporting a placement.

The compaction routine repeatedly runs this heuristic while bisecting the
allowable datum shift, with `zeta_p = z_shift / l1`. A positive shift indicates
forward compaction within the cylindrical datum range; a negative shift means
that the algorithm found a placement only after extending the cylinder aft of
the original bulkhead. Forward compaction is capped at `z_shift = l1`, so
`zeta_p = 1` is the maximum *tested* value, not evidence that the tanks are
positioned as far forward as physically possible.

**Caveats:**

- A sampled feasible placement is a candidate layout, not a proof of exact
  continuous containment or of global optimality.
- A failed search is not proof of physical infeasibility. It can miss a valid
  arrangement when escape requires coordinated moves or a temporary increase in
  constraint violation.
- Bisection assumes reliable feasibility decisions. A missed feasible trial
  can make the reported compaction pessimistic, and a negative result does not
  establish that an aft shift is physically necessary. The numerical bisection
  tolerance is not a bound on global packing error.

**TODO — reformulate the general packaging algorithm:** investigate jointly
optimizing tank positions with general constraints and a bounded global or
population-based search followed by local refinement, rather than continually
adding layout-specific starts. Benchmark alternatives against the existing
cases and independent feasible examples, measuring success rates, runtime,
clearance accuracy and compaction quality. Retain a constructive fallback where
appropriate, distinguish search failure from proven infeasibility, and revisit
the compaction search and continuous-clearance verification. No particular
replacement or global-optimality guarantee has yet been established.

## General Spirit of the Code

TOPLAB is designed around a few core ideas:

- Physics-first, architecture-second: governing equations and thermodynamic consistency are treated as primary design constraints, and software structure is built to preserve them.
- Graph-based system modelling: fuel systems are represented as directed networks of nodes and edges, so topology changes are handled in configuration rather than by rewriting solver code.
- Modular components: tanks, couplings, valves, peripheral conditioning elements, and thermal models are implemented as composable building blocks.
- Configuration-driven studies: scenarios are expressed in YAML and executed through common orchestration paths, enabling reproducible comparisons across missions and architectures.
- Extensibility with control: new mechanisms (for example, edge models or component chains) are intended to be added as explicit modules, not ad hoc special cases.

In practice, this means the codebase aims to make it easy to:

1. Encode a new multi-tank architecture from configuration.
2. Run the same numerical machinery across different mission profiles.
3. Compare physical assumptions and design choices without duplicating solver logic.


## Code Architecture

Every analysis follows one pipeline: a YAML file becomes a typed config, the config is turned into a network and a demand, tanks are sized as pure functions, a pure right-hand side is integrated by a hybrid solver, and the finished run is bundled into a read-only `RunResult` that post-processing, reports and plots consume.

```mermaid
flowchart LR
    YAML[/"YAML + mission CSV"/] --> CFG["config/<br/>load_config -> AnalysisConfig"]
    CFG --> NET["network/<br/>Network, mixers, edges"]
    CFG --> DEM["demand/<br/>Demand per mission"]
    CFG --> SIZ["sizing/<br/>size_tank -> TankDesign"]
    NET --> SYS
    DEM --> SYS
    SIZ --> SYS
    subgraph SIM["simulation"]
        SYS["system/<br/>TankSystem (pure RHS)"] --> HYB["solver/<br/>hybrid integration + stopping"]
        CPL["coupling/<br/>edge registry, valves, iHEX"] --> SYS
        FLU["fluids/<br/>fluid properties, valve_flow"] --> SYS
        DYN["dynamics/ + thermodynamics/<br/>tank models"] --> SYS
    end
    HYB --> RR["orchestration/<br/>RunResult"]
    RR --> POST["post/<br/>mass balance, iHEX, streams"]
    RR --> REP["report/ + plotting/<br/>summary, figures"]
    CFG --> OPT["optimization/<br/>CandidateEvaluator, SQP, NSGA-II"]
    OPT -. "apply_design + dormancy + packaging" .-> SIM
    PKG["packaging/<br/>aft_placement"] --> OPT
```

| Layer | Package | Responsibility |
|-------|---------|----------------|
| Input | `config/` | Parse YAML into frozen, validated dataclasses (`AnalysisConfig`, `TankSpec`, `MissionSpec`, `EdgeSpec`). |
| Topology | `network/` | Tank indexing, mixers with `flow_fraction`, coupling edges, demand routing. |
| Demand | `demand/` | Single mission-flow interface (combined or GT/FC split) shared by every consumer. |
| Design | `sizing/` | `size_tank(spec) -> TankDesign`, no side effects. |
| Physics | `fluids/`, `dynamics/`, `thermodynamics/` | Fluid properties, single-phase and two-phase tank models, adiabatic pipe-orifice-pipe valve flow. |
| Coupling | `coupling/` | Edge registry. An edge owns its extra states, its pure `flow(t, tank_states, x)` and its mode-switch events. |
| System | `system/` | `TankSystem`: assembles the pure right-hand side from tanks and edges. |
| Solver | `solver/` | Hybrid integration (continuous ODE plus terminal events for mode switches) and stopping criteria. |
| Orchestration | `orchestration/` | `SystemOrchestrator` wires the pipeline; `RunResult` is the read-only output bundle. |
| Output | `post/`, `report/`, `plotting/` | Mass-balance validation, iHEX sizing, stream data, summaries and figures. |
| Packaging | `packaging/` | Aft-fuselage placement and packaging margin. |
| Optimisation | `optimization/` | Design variables, shared `CandidateEvaluator` (discharge, dormancy, packaging), SQP and NSGA-II. |
| Legacy | `legacy/` | Fenced-off feedforward pressure enforcer and old `FlowPhysics`; deprecated. |

Optimisers never write temporary YAML files. A candidate design is produced by `apply_design` (a `dataclasses.replace` on the typed config) and evaluated in-process.

## Examples

A selection of ready-to-run analyses lives under `examples/`. Each example
follows the same pattern as toplab-apps studies: a driver script, a YAML
configuration, and shared mission CSVs read from `missions/`.

Run from the repository root after installing the package:

```bash
python examples/single_tank_cch2/driver_single_tank_cch2.py
```

Available examples:

| Directory | Description |
|-----------|-------------|
| `single_tank_ch2` | Gaseous hydrogen single-tank discharge |
| `single_tank_cch2` | Cryo-compressed hydrogen single-tank discharge |
| `single_tank_slh2` | Subcooled liquid hydrogen single-tank discharge |
| `coupled_ch2_cch2` | CH2–CCH2 coupled system with pressure compensation |
| `coupled_ch2_lh2` | CH2–LH2 coupled system with flow-controlled pressurisation |
| `optimization_two_tank_cch2` | Two CcH2 tanks on the ATR72 mission: SQP (`python -m toplab.optimization.runners sqp two_tank_cch2_sqp.yaml`) and NSGA-II (`driver_nsga2_two_tank_cch2.py`) over the tank radii |

The NASA Modified Lockheed MLI heat-flux correlation can be inspected with
`python examples/modified_lockheed_mli.py`. It prints component heat fluxes for
representative cryogenic temperatures and thicknesses, plots total heat flux,
and reports a residual-gas pressure sensitivity. The script saves the figures
as `examples/output/modified_lockheed_thickness_sweep.png` and
`examples/output/modified_lockheed_pressure_sensitivity.png`.

The Modified Lockheed model is a semi-empirical MLI correlation returning
`q` in W/m². Temperatures are in K, layer density is in layers/cm, and
physical insulation thickness is in m, and interstitial pressure is in mbar.
`Cs`, `Cr`, and `Cg` are empirical constants; the published Modified Lockheed
defaults are `Cs = 2.4e-4`, `Cr = 4.944e-10`, and `Cg = 1.46e4`, with
`epsilon = 0.031`. `Cg` uses the published torr-based convention; pressure
is converted internally (1 torr = 1013.25/760 mbar). To migrate existing
configs, replace `pressure_torr` with `pressure_mbar` and multiply its value
by 1013.25/760; the old key is rejected. Its default
degradation factor `Df = 1` represents ideal blanket performance; practical
tank-applied MLI may require a degradation factor to account for seams,
penetrations, edges, and installation imperfections. Configure this option as
`model: modified_lockheed` in the insulation block; available correlation
settings include `layer_density`, `pressure_mbar`, `emissivity_mli`,
`degradation_factor`, `Cs`, `Cr`, and `Cg`. Effective insulation
`density` and constant `specific_heat` continue to use the existing lumped
thermal-mass treatment.

For a tank without insulation, set `thermal_mode: uninsulated` and `thickness: 0.0`
in its insulation block. The outer shell remains present and is assumed to be in
perfect thermal contact with the structure: their heat capacities are combined and
ambient heat exchange is applied to their common temperature. Insulation and shell
temperature slots are reconstructed from the structure temperature in results;
there is no insulation mass. Shell thickness and ambient heat-transfer parameters
remain required. This is a physical assumption, not a model of contact resistance.

The outer shell is configured with `alpha_shell` (ambient convective coefficient)
and `emissivity_shell`. The legacy names `alpha_amb` and `emissivity` are still
accepted for the shell; `emissivity` only refers to the MLI emissivity when
`emissivity_shell` is also given.

The supported insulation selections are foam (`foam` or `rohacell`) and
`modified_lockheed`. The previous equivalent MLI conductivity-fit option
(`mli`) is not working and is rejected by configuration loading; it is
retained only as historical code and is not covered by tests.

Reference: Hastings, L. J., Hedayat, A., and Brown, T. M.,
"Analytical Modeling and Test Correlation of Variable Density Multilayer
Insulation for Cryogenic Storage," NASA/TM-2004-213175.

## Analyses and Optimisation Studies

Full analysis and optimisation case sets live in the companion repository
**toplab-apps**. See that repository for the complete study suite and its
own environment setup instructions.

## Contact

For questions related to the paper or early access inquiries:

- d.raso@tudelft.nl

---

## Citation

If you use this work, please cite:

```bibtex
@article{raso2026,
	title     = {A thermomechanical model of on-board multi-state hydrogen fuel systems in aviation},
	author    = {Dante Raso and Nils Wieja and Jan Conde-Wolter and Lukas Hauser and Christoph Ebert and Bianca Giovanardi and Maik Gude and Julien van Campen},
	journal   = {Proceedings of the 2nd Vienna Aviation Days},
	publisher = {Springer Nature},
	year      = {2026}
}
```
