"""Typed candidate evaluation shared by the optimisers.

A candidate is a list of :class:`DesignVariable` values applied to the typed
``AnalysisConfig`` with ``dataclasses.replace``; no YAML is written. Evaluation
runs the discharge mission, the dormancy hold and aft-fuselage packaging.
"""

from __future__ import annotations

import copy
import csv
import contextlib
import os
import re
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml

from toplab.config import AnalysisConfig, load_config
from toplab.optimization.insulation_sizing import (
    DormancyPoint, InsulationGrid, size_tank_insulations)
from toplab.packaging.aft_placement import (
    AftFuselageDimensions, check_tank_radii_fit, maximize_packaging_compaction)

PARAMETERS = ("radius", "phi", "insulation_thickness")
# Every metric reported per candidate (SQP may target any of them).
OBJECTIVES = ("eta_g", "eta_v", "eta_vent", "zeta_p")
# Metrics NSGA-II maximises. Venting is a dormancy constraint (g_dorm), not an objective.
NSGA2_OBJECTIVES = ("eta_g", "eta_v", "zeta_p")
RESIDUAL_NAMES = ("g_dis", "g_dorm", "g_packaging")
_ALIASES = {"r": "radius", "t_ins": "insulation_thickness"}
# Residual assigned to every constraint of a candidate that failed to evaluate.
FAILED_VIOLATION = 1.0e3
SECONDS_PER_HOUR = 3600.0
# Wall-clock limit for one candidate evaluation; ``evaluation_timeout_s`` in the YAML overrides it.
DEFAULT_EVALUATION_TIMEOUT_S = 600.0


@dataclass(frozen=True)
class TankDesign:
    radius: float
    phi: float
    insulation_thickness: float


@dataclass(frozen=True)
class DesignVariable:
    """One scalar design variable on one tank (``tank`` is the 1-based tank index)."""
    tank: int
    parameter: str
    lower: float
    upper: float
    baseline: float

    @property
    def name(self) -> str:
        return f"{self.parameter}_{self.tank}"


def parse_design_variables(raw: Mapping[str, Mapping[str, float]]) -> list[DesignVariable]:
    """Parse ``{radius_1: {min, max, baseline}, ...}`` into an ordered list."""
    variables = []
    for name, spec in raw.items():
        match = re.fullmatch(r"(radius|phi|insulation_thickness|r|t_ins)(?:_?(\d+))?", name)
        if match is None:
            raise ValueError(
                f"Design variable '{name}' must be '<parameter>' or '<parameter>_<tank>' "
                f"with parameter in {PARAMETERS}.")
        parameter = _ALIASES.get(match.group(1), match.group(1))
        # A bare name (e.g. 'radius') targets tank 1.
        tank = int(match.group(2)) if match.group(2) else 1
        variables.append(DesignVariable(tank, parameter, float(spec["min"]),
                                        float(spec["max"]), float(spec["baseline"])))
    if not variables:
        raise ValueError("design_variables must define at least one variable.")
    names = [v.name for v in variables]
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate design variables after alias resolution: {names}.")
    for variable in variables:
        if not variable.lower < variable.upper:
            raise ValueError(f"Design variable '{variable.name}' needs min < max.")
        if not variable.lower <= variable.baseline <= variable.upper:
            raise ValueError(f"Design variable '{variable.name}' baseline lies outside [min, max].")
    return variables


def apply_design(config: AnalysisConfig, variables: Sequence[DesignVariable],
                 values: Sequence[float]) -> AnalysisConfig:
    """Return a copy of ``config`` with the design values applied and mission sizing disabled."""
    if len(values) != len(variables):
        raise ValueError(f"Expected {len(variables)} design values, got {len(values)}.")
    geometries = []
    materials = []
    for tank in config.tanks:
        geometry = dict(tank.geometry)
        # A fixed radius replaces mission sizing for every tank, including untouched ones.
        geometry.pop("mission_based_sizing", None)
        geometries.append(geometry)
        materials.append(copy.deepcopy(tank.materials))
    for variable, value in zip(variables, values):
        if not 1 <= variable.tank <= len(geometries):
            raise ValueError(f"Design variable {variable.name} refers to a tank that does not exist.")
        index = variable.tank - 1
        if variable.parameter == "insulation_thickness":
            materials[index].setdefault("insulation", {})["thickness"] = float(value)
        else:
            geometries[index][variable.parameter] = float(value)
    tanks = [replace(tank, geometry=g, materials=m)
             for tank, g, m in zip(config.tanks, geometries, materials)]
    return replace(config, tanks=tanks, dormancy_check=None,
                   output={**config.output, "silent": True, "save_plots": False, "save_data": False})


def with_insulation(config: AnalysisConfig, thickness: float | Sequence[float]) -> AnalysisConfig:
    """Return a copy with the specified insulation thickness for each tank [m]."""
    thicknesses = ([float(thickness)] * len(config.tanks) if isinstance(thickness, (int, float))
                   else list(thickness))
    if len(thicknesses) != len(config.tanks):
        raise ValueError("Insulation thickness count must match the tank count.")
    tanks = []
    for tank, value in zip(config.tanks, thicknesses):
        materials = copy.deepcopy(tank.materials)
        materials.setdefault("insulation", {})["thickness"] = float(value)
        tanks.append(replace(tank, materials=materials))
    return replace(config, tanks=tanks)


def packaging_dimensions(config: AnalysisConfig) -> AftFuselageDimensions:
    values = (config.packaging or {}).get("aft_fuselage_dimensions")
    if not values:
        raise ValueError("Base configuration must define packaging.aft_fuselage_dimensions.")
    return AftFuselageDimensions(**{key: float(value) for key, value in values.items()})


def maximum_outer_radii(config: AnalysisConfig, variables: Sequence[DesignVariable],
                        max_insulation: float | None = None) -> list[float]:
    """Largest outer envelope radius [m] each tank can reach within the design bounds.

    Sums inner radius at its upper bound, liner, netting-analysis composite wall at that
    radius, the thickest insulation and the outer shell. ``max_insulation`` is the upper
    bound of an internally sized insulation grid; otherwise the thickness design variable's
    upper bound, or the configured thickness, is used.
    """
    from toplab.tank_design.structural_models import CompositeCylinder, CompositeSphericalEndCap

    radii = []
    for index, tank in enumerate(config.tanks, 1):
        bounds = {v.parameter: v for v in variables if v.tank == index}
        radius_var = bounds.get("radius")
        radius = radius_var.upper if radius_var else tank.geometry.get("radius")
        if radius is None:
            raise ValueError(f"Tank {index} has no radius in the base configuration to bound.")
        materials = tank.materials
        insulation = materials.get("insulation", {})
        if str(insulation.get("thermal_mode", "transient_lumped")).strip().lower() == "uninsulated":
            t_ins = 0.0
        elif max_insulation is not None:
            t_ins = max_insulation
        elif "insulation_thickness" in bounds:
            t_ins = bounds["insulation_thickness"].upper
        else:
            t_ins = float(insulation["thickness"])
        operating_limits = tank.operating_limits
        design_pressure = operating_limits.get("venting_pressure")
        if design_pressure is None:
            from toplab.sizing import defaults

            design_pressure = (
                float(tank.initial_conditions["pressure"]) * defaults.VENTING_PRESSURE_FACTOR
            )
        pressure = float(design_pressure) * float(materials["safety_margin"])
        composite = tank.nist_materials()["composite"]

        class _Section:
            pass
        section = _Section()
        section.radius, section.material = float(radius), composite
        wall = max(CompositeCylinder().compute_thickness(section, pressure),
                   CompositeSphericalEndCap().compute_thickness(section, pressure))
        radii.append(float(radius) + float(materials["liner"]["thickness"]) + wall
                     + t_ins + float(insulation["shell_thickness"]))
    return radii


def check_packaging_bounds(config: AnalysisConfig, variables: Sequence[DesignVariable],
                           max_insulation: float | None = None) -> None:
    """Reject design bounds that could produce a tank wider than the fuselage cylinder.

    Such a design cannot be packaged at any datum shift, so the run is refused up front.
    """
    if not (config.packaging or {}).get("aft_fuselage_dimensions"):
        return
    dims = packaging_dimensions(config)
    try:
        check_tank_radii_fit(maximum_outer_radii(config, variables, max_insulation), dims)
    except ValueError as exc:
        raise ValueError(f"Design variable bounds are not packageable: {exc}") from exc


@dataclass
class CandidateResult:
    designs: list[TankDesign] = field(default_factory=list)
    eta_g: float = 0.0
    eta_v: float = 0.0
    eta_vent: float = 0.0
    zeta_p: float = 0.0
    f_vent: float = 0.0
    vented_mass_kg: float = 0.0
    per_tank_vented_fraction: list[float] = field(default_factory=list)
    discharge_residuals: list[float] = field(default_factory=list)
    discharge_residual: float = 0.0
    discharge_failure_consumer: str = ""
    discharge_failure_reason: str = ""
    mission_duration_s: float = 0.0
    dormancy_residuals: list[float] = field(default_factory=list)
    dormancy_residual: float = 0.0
    packaging_feasible: bool = False
    packaging_evaluated: bool = False
    packaging_screened: bool = False
    packages: bool = False
    z_shift_star: float = 0.0
    mission_completed: bool = False
    initial_hydrogen_masses_kg: list[float] = field(default_factory=list)
    final_hydrogen_masses_kg: list[float] = field(default_factory=list)
    structural_masses_kg: list[float] = field(default_factory=list)  # liner + composite wall
    insulation_masses_kg: list[float] = field(default_factory=list)
    shell_masses_kg: list[float] = field(default_factory=list)
    dry_masses_kg: list[float] = field(default_factory=list)  # structure + insulation + outer shell
    internal_volumes_m3: list[float] = field(default_factory=list)
    external_volumes_m3: list[float] = field(default_factory=list)
    placements: list[Any] = field(default_factory=list)
    error: str | None = None
    # Provenance: ``eval_id`` is assigned once by the optimiser driver (rank 0) per executed
    # candidate; ``worker_rank``/``pid`` record where the analysis actually ran.
    # Set when discharge fails and dormancy sizing is skipped.
    discharge_failed: bool = False
    # Scalar alias for single-tank studies; multi-tank results use the per-tank lists.
    t_ins_star: float | None = None
    t_ins_stars: list[float] = field(default_factory=list)
    tank_sizing_statuses: list[str] = field(default_factory=list)
    vent_onset_s: list[float | None] = field(default_factory=list)
    dormancy_complete: bool | None = None
    sizing_status: str = ""
    n_dormancy_evals: int = 0
    eval_id: int = 0
    worker_rank: int = 0
    pid: int = 0

    @property
    def feasible(self) -> bool:
        return (self.error is None and self.mission_completed and
                self.discharge_residual <= 0.0 and self.dormancy_residual <= 0.0 and
                self.packaging_feasible)

    @property
    def objectives(self) -> list[float]:
        return [self.eta_g, self.eta_v, self.eta_vent, self.zeta_p]


def physical_residuals(result: CandidateResult) -> dict[str, float]:
    """Return the physical constraints in ``g <= 0`` form.

    ``g_dis`` is the discharge shortfall in hours, ``g_dorm`` the largest per-tank
    vented fraction relative to its limit minus one (legacy mode), or the normalized
    shortfall to the required first-vent time (no-vent mode), and ``g_packaging`` the negated
    packaging compaction margin ``-zeta_p``. A candidate that failed to evaluate
    violates every constraint by :data:`FAILED_VIOLATION`.
    """
    if result.error is not None:
        return {name: FAILED_VIOLATION for name in RESIDUAL_NAMES}
    if result.discharge_failed:
        # Dormancy is unknown; packaging may have been screened at the initial thickness.
        return {"g_dis": float(result.discharge_residual) / SECONDS_PER_HOUR,
                "g_dorm": 0.0,
                "g_packaging": -float(result.zeta_p) if result.packaging_evaluated else 0.0}
    return {"g_dis": float(result.discharge_residual) / SECONDS_PER_HOUR,
            "g_dorm": float(result.dormancy_residual),
            "g_packaging": -float(result.zeta_p)}


def dormancy_limits(base: AnalysisConfig, cfg: Mapping[str, Any]) -> tuple[float, float]:
    """Return ``(hold_period_s, maximum_vented_fraction)``.

    The optimisation YAML ``dormancy`` section wins; otherwise the base config's
    ``dormancy_check`` supplies ``duration_h`` and ``maximum_vented_percentage``,
    ``maximum_loss_percent`` or ``maximum_loss_percent_per_hour`` (scaled by the hold).
    An absent or zero limit selects first-vent dormancy.
    """
    settings = cfg.get("dormancy", {}) or {}
    check = base.dormancy_check or {}
    hours = settings.get("hold_period_h", check.get("duration_h"))
    if hours is None:
        raise ValueError("Define dormancy.hold_period_h or dormancy_check.duration_h.")
    hours = float(hours)
    percent = settings.get("maximum_vented_percentage", check.get("maximum_vented_percentage"))
    if percent is None:
        percent = check.get("maximum_loss_percent")
    if percent is None and "maximum_loss_percent_per_hour" in check:
        percent = float(check["maximum_loss_percent_per_hour"]) * hours
    percent = 0.0 if percent is None else float(percent)
    if hours <= 0.0 or percent < 0.0:
        raise ValueError("Dormancy hold must be positive and the vent loss limit nonnegative.")
    return hours * SECONDS_PER_HOUR, percent / 100.0


def venting_performance(vented_fraction: float, maximum_vented_fraction: float) -> float:
    """Return the signed venting performance; values below zero are retained."""
    if maximum_vented_fraction <= 0.0:
        raise ValueError("maximum_vented_fraction must be positive.")
    return 1.0 - float(vented_fraction) / float(maximum_vented_fraction)


def _mpi_rank() -> int:
    try:
        from mpi4py import MPI
        return int(MPI.COMM_WORLD.Get_rank())
    except ImportError:
        return 0


class CandidateEvaluator:
    """Evaluate discharge, dormancy, system metrics and aft packaging for one design."""

    def __init__(self, base_config: AnalysisConfig, variables: Sequence[DesignVariable],
                 maximum_vented_fraction: float, hold_period_s: float, progress: bool = True,
                 skip_after_discharge_failure: bool = False,
                 insulation_grid: InsulationGrid | None = None,
                 evaluation_timeout_s: float | None = DEFAULT_EVALUATION_TIMEOUT_S) -> None:
        self.evaluation_timeout_s = evaluation_timeout_s
        self.base_config = base_config
        self.variables = list(variables)
        self.packaging_dimensions = packaging_dimensions(base_config)
        self.maximum_vented_fraction = float(maximum_vented_fraction)
        self.hold_period_s = float(hold_period_s)
        self.progress = bool(progress)
        # Skip dormancy when the mission is not completed (NSGA-II only).
        self.skip_after_discharge_failure = bool(skip_after_discharge_failure)
        settings = (base_config.packaging or {}).get("placement", {})
        converters = {
            "max_iterations": int, "initial_step": float, "minimum_step": float,
            "step_reduction": float, "n_axial_samples": int, "n_circumferential_samples": int,
        }
        self.placement_options = {key: convert(settings[key]) for key, convert in converters.items()
                                  if key in settings}
        # When set, insulation is sized internally on this grid instead of being a design variable.
        self.insulation_grid = insulation_grid
        self.evaluation_count = 0
        self._stdout = sys.stdout

    insulation_grid: InsulationGrid | None = None
    evaluation_timeout_s: float | None = None

    def _progress(self, message: str) -> None:
        if self.progress:
            print(f"[evaluation {self.evaluation_count}] {message}", file=self._stdout, flush=True)

    def evaluate(self, values: Sequence[float]) -> CandidateResult:
        """Evaluate one design; failures are captured in ``CandidateResult.error``.

        The simulation's own console output is suppressed; only progress lines are shown.
        With ``evaluation_timeout_s`` set, the evaluation runs in a child process that is killed
        when the limit is exceeded and the candidate is reported as an error.
        """
        self._stdout = sys.stdout
        if self.evaluation_timeout_s:
            result = self._evaluate_with_timeout(values)
        else:
            result = self._evaluate_quiet(values)
        result.pid = os.getpid()
        result.worker_rank = _mpi_rank()
        return result

    def _evaluate_quiet(self, values: Sequence[float]) -> CandidateResult:
        with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
            return self._evaluate(values)

    def _evaluate_with_timeout(self, values: Sequence[float]) -> CandidateResult:
        # A hung solver sits in compiled code, where signals cannot interrupt it, so the
        # evaluation runs in a forked child that can always be killed.
        import multiprocessing

        context = multiprocessing.get_context("fork")
        receiver, sender = context.Pipe(duplex=False)

        def child() -> None:
            try:
                sender.send(self._evaluate_quiet(values))
            except BaseException as exc:  # unpicklable or unexpected failure
                sender.send(f"{type(exc).__name__}: {exc}")
            finally:
                sender.close()
                os._exit(0)

        process = context.Process(target=child, daemon=True)
        process.start()
        sender.close()
        timeout = float(self.evaluation_timeout_s)
        payload: Any = None
        if receiver.poll(timeout):
            try:
                payload = receiver.recv()
            except EOFError:
                payload = "evaluation process died without returning a result"
        else:
            payload = TimeoutError(f"evaluation exceeded the {timeout:g} s time limit and was killed")
        receiver.close()
        if process.is_alive():
            process.kill()
        process.join()
        self.evaluation_count += 1
        if isinstance(payload, CandidateResult):
            return payload
        message = f"{type(payload).__name__}: {payload}" if isinstance(payload, Exception) else str(payload)
        self._progress(f"error={message}")
        return CandidateResult(error=message)

    @staticmethod
    def _designs(candidate: AnalysisConfig, orchestrator: Any) -> list[TankDesign]:
        return [TankDesign(float(g.radius), float(g.phi),
                           float(candidate.tanks[i].materials.get("insulation", {}).get("thickness", 0.0)))
                for i, g in enumerate(orchestrator.tank_geometries)]

    def _run_discharge(self, candidate: AnalysisConfig, result: CandidateResult) -> Any:
        """Run the mission; fill the discharge fields, ``eta_g`` and ``eta_v``. Returns the orchestrator."""
        from toplab.orchestration.system_orchestrator import SystemOrchestrator

        orchestrator = SystemOrchestrator(candidate, verbosity="quiet")
        discharge = orchestrator.run_simulation()
        tank_count = len(orchestrator.tank_geometries)
        target_s = float(orchestrator.tank_system.config.MISSION_DURATION)
        actual_s = float(discharge.times[-1])
        failures = [outcome for outcome in getattr(orchestrator, "delivery", {}).values()
                    if outcome.first_failure_s is not None]
        if failures:
            first = min(failures, key=lambda outcome: outcome.first_failure_s)
            actual_s = min(actual_s, first.first_failure_s)
            result.discharge_failure_consumer = str(first.consumer)
            result.discharge_failure_reason = "insufficient delivery pressure"
        result.mission_duration_s = target_s
        result.mission_completed = actual_s >= target_s and not failures
        result.discharge_residuals = [target_s - actual_s] * tank_count
        if failures and actual_s >= target_s:
            result.discharge_residuals = [1e-9] * tank_count
        result.discharge_residual = max(result.discharge_residuals, default=0.0)
        result.initial_hydrogen_masses_kg = [
            float(discharge.multi_tank_states[0].get_tank_state(i).fuel_mass) for i in range(tank_count)]
        result.final_hydrogen_masses_kg = [
            float(discharge.multi_tank_states[-1].get_tank_state(i).fuel_mass) for i in range(tank_count)]
        properties = orchestrator.tank_system._cached_tank_properties
        result.structural_masses_kg = [
            float(properties[i]["liner_mass"]) + float(properties[i]["wall_mass"])
            for i in range(tank_count)]
        result.insulation_masses_kg = [float(properties[i]["foam_mass"]) for i in range(tank_count)]
        result.shell_masses_kg = [float(properties[i]["shell_mass"]) for i in range(tank_count)]
        result.dry_masses_kg = [s + f + o for s, f, o in zip(
            result.structural_masses_kg, result.insulation_masses_kg, result.shell_masses_kg)]
        result.internal_volumes_m3 = [float(properties[i]["volume"]) for i in range(tank_count)]
        result.external_volumes_m3 = [float(properties[i]["outer_volume"]) for i in range(tank_count)]
        hydrogen = sum(result.initial_hydrogen_masses_kg)
        # Same system definition as the report: fuel / (fuel + total dry mass incl. insulation and shell).
        total_mass = hydrogen + sum(result.dry_masses_kg)
        result.eta_g = hydrogen / total_mass if total_mass > 0.0 else 0.0
        external = sum(result.external_volumes_m3)
        result.eta_v = sum(result.internal_volumes_m3) / external if external > 0.0 else 0.0
        outcome = "mission completed" if result.mission_completed else "mission NOT completed"
        self._progress(f"  discharge done: {outcome} (actual {actual_s:.1f} s, target {target_s:.1f} s), "
                       f"eta_g={result.eta_g:.4f}, eta_v={result.eta_v:.4f}")
        return orchestrator

    def _run_dormancy(self, candidate: AnalysisConfig) -> DormancyPoint:
        """Run the hold and return the worst per-tank loss or first-vent time residual."""
        from toplab.orchestration.run_analysis import run_dormancy_check

        dormancy_case = replace(candidate, dormancy_check={
            "enabled": True, "duration_h": self.hold_period_s / 3600.0,
            "maximum_loss_percent": self.maximum_vented_fraction * 100.0})
        dormancy = run_dormancy_check(dormancy_case, silent=True)
        initial = [t["initial_mass_kg"] for t in dormancy["tanks"]]
        vented = [t["vented_mass_kg"] for t in dormancy["tanks"]]
        fractions = [v / m if m > 0.0 else 0.0 for v, m in zip(vented, initial)]
        limit = self.maximum_vented_fraction
        onsets = ([t.get("vent_onset_s") for t in dormancy["tanks"]] if limit > 0.0 else
                  [t["vent_onset_s"] for t in dormancy["tanks"]])
        if limit > 0.0:
            residuals = [f / limit - 1.0 for f in fractions]
        else:
            residuals = [0.0 if t is None else 1.0 - t / self.hold_period_s for t in onsets]
        f_vent = sum(vented) / sum(initial) if sum(initial) > 0.0 else 0.0
        return DormancyPoint(max(residuals, default=0.0), f_vent,
                             {"vented_mass_kg": sum(vented), "per_tank_vented_fraction": fractions,
                              "residuals": residuals, "vent_onset_s": onsets,
                              "complete": dormancy.get("complete", True)})

    @staticmethod
    def _record_dormancy(result: CandidateResult, point: DormancyPoint, limit: float) -> None:
        data = point.data
        result.vented_mass_kg = data["vented_mass_kg"]
        result.per_tank_vented_fraction = data["per_tank_vented_fraction"]
        result.f_vent = point.f_vent
        result.eta_vent = (venting_performance(point.f_vent, limit) if limit > 0.0 else
                           -point.g_dorm)
        result.vent_onset_s = data.get("vent_onset_s", [])
        result.dormancy_complete = data.get("complete", True)
        result.dormancy_residuals = data["residuals"]
        result.dormancy_residual = point.g_dorm

    def _run_packaging(self, orchestrator: Any, result: CandidateResult) -> None:
        properties = orchestrator.tank_system._cached_tank_properties
        tank_count = len(orchestrator.tank_geometries)
        radii = [float(properties[i]["outer_diameter"]) / 2.0 for i in range(tank_count)]
        half_lengths = [float(properties[i].get("cylindrical_section_length", 0.0)) / 2.0
                        for i in range(tank_count)]
        packaging = maximize_packaging_compaction(
            radii, half_lengths, self.packaging_dimensions, **self.placement_options)
        result.packaging_evaluated = True
        result.packaging_feasible = result.packages = bool(packaging.feasible)
        result.z_shift_star = float(packaging.z_shift)
        result.zeta_p = float(packaging.zeta_p)
        result.placements = packaging.placements

    def _evaluate(self, values: Sequence[float]) -> CandidateResult:
        result = CandidateResult()
        self.evaluation_count += 1
        started = time.perf_counter()
        self._progress(f"start, design vector x={[float(v) for v in values]}")
        try:
            candidate = apply_design(self.base_config, self.variables, values)
            if self.insulation_grid is not None:
                self._evaluate_sized(candidate, result)
            else:
                self._evaluate_fixed(candidate, result)
        except Exception as exc:
            result.error = f"{type(exc).__name__}: {exc}"
            self._progress(f"error={result.error}")
        self._progress(f"done elapsed={time.perf_counter() - started:.1f}s "
                       f"objectives={result.objectives} feasible={result.feasible}")
        return result

    def _evaluate_fixed(self, candidate: AnalysisConfig, result: CandidateResult) -> None:
        """Insulation comes from the candidate itself (design variable or base config)."""
        self._progress("step 1 of 3: discharge")
        orchestrator = self._run_discharge(candidate, result)
        if self.skip_after_discharge_failure and not result.mission_completed:
            result.discharge_failed = True
            result.designs = self._designs(candidate, orchestrator)
            self._progress("step 2 of 3: dormancy skipped, discharge failed")
            self._progress("step 3 of 3: packaging at screening thickness")
            self._run_packaging(orchestrator, result)
            result.packaging_screened = True
            return
        self._progress("step 2 of 3: dormancy")
        point = self._run_dormancy(candidate)
        self._record_dormancy(result, point, self.maximum_vented_fraction)
        result.n_dormancy_evals = 1
        self._progress(f"  dormancy done: f_vent={result.f_vent:.6g}, g_dorm={result.dormancy_residual:.6g}")
        self._progress("step 3 of 3: packaging")
        self._run_packaging(orchestrator, result)
        self._progress(f"  packaging done: feasible={result.packaging_feasible}, zeta_p={result.zeta_p:.4f}")
        result.designs = self._designs(candidate, orchestrator)

    def _evaluate_sized(self, candidate: AnalysisConfig, result: CandidateResult) -> None:
        """Discharge check, discrete insulation sizing, then the full design at ``t_ins*``.

        Order: discharge (screen) -> dormancy (sizing) -> discharge again only if ``t*`` differs
        from the screening thickness -> packaging, so packaging never precedes the dynamic analyses.
        """
        grid = self.insulation_grid
        fixed = tuple(str(t.materials.get("insulation", {}).get("thermal_mode", "")).strip().lower()
                      == "uninsulated" for t in candidate.tanks)
        if any(is_fixed and float(t.materials["insulation"]["thickness"]) != 0.0
               for t, is_fixed in zip(candidate.tanks, fixed)):
            raise ValueError("Uninsulated tanks must have zero configured insulation thickness.")
        if not all(fixed) and grid.t_max <= 0.0:
            raise ValueError("Insulated tanks require a positive grid maximum.")
        screen = next((t for t in grid.values if t > 0.0), 0.0)
        screening_thicknesses = tuple(0.0 if is_fixed else screen for is_fixed in fixed)
        screening_candidate = with_insulation(candidate, screening_thicknesses)
        self._progress(f"step 1 of 3: discharge (screening thicknesses {screening_thicknesses} m)")
        screening = self._run_discharge(screening_candidate, result)
        if self.skip_after_discharge_failure and not result.mission_completed:
            result.discharge_failed = True
            result.sizing_status = "discharge_failed"
            result.designs = self._designs(screening_candidate, screening)
            self._progress("step 2 of 3: dormancy skipped, discharge failed")
            self._progress("step 3 of 3: packaging at screening thickness")
            self._run_packaging(screening, result)
            result.packaging_screened = True
            return

        self._progress("step 2 of 3: dormancy (insulation sizing by bisection)")
        def dormancy_at(thicknesses: tuple[float, ...]) -> DormancyPoint:
            point = self._run_dormancy(with_insulation(candidate, thicknesses))
            self._progress(f"  bisection: t_ins={thicknesses}, "
                           f"f_vent={point.f_vent:.6g}, g_dorm={point.g_dorm:.6g}")
            return point

        sizing = size_tank_insulations(dormancy_at, grid, len(candidate.tanks), fixed)
        if sizing.status == "nonconverged":
            raise RuntimeError("Coupled insulation sizing did not converge; no sized design is reported.")
        final = with_insulation(candidate, sizing.thicknesses)
        if sizing.thicknesses == screening_thicknesses:
            orchestrator = screening
        else:
            self._progress(f"  re-running discharge at t_ins*={sizing.thicknesses}")
            orchestrator = self._run_discharge(final, result)
        result.t_ins_stars = list(sizing.thicknesses)
        result.tank_sizing_statuses = list(sizing.statuses)
        if len(sizing.thicknesses) == 1:
            result.t_ins_star = sizing.thicknesses[0]
        result.sizing_status = sizing.statuses[0] if len(sizing.thicknesses) == 1 else sizing.status
        result.n_dormancy_evals = sizing.n_evaluations
        self._record_dormancy(result, sizing.point, self.maximum_vented_fraction)
        self._progress(f"  dormancy complete after {sizing.n_evaluations} simulations: "
                       f"t_ins*={sizing.thicknesses} ({sizing.status})")
        self._progress("step 3 of 3: packaging")
        self._run_packaging(orchestrator, result)
        self._progress(f"  packaging done: feasible={result.packaging_feasible}, zeta_p={result.zeta_p:.4f}")
        result.designs = self._designs(final, orchestrator)


@dataclass
class OptimizationProblem:
    """Everything an optimiser needs, built from one optimisation YAML."""
    path: Path
    cfg: dict[str, Any]
    base_config: AnalysisConfig
    variables: list[DesignVariable]
    evaluator: Any

    @property
    def bounds(self) -> list[tuple[float, float]]:
        return [(v.lower, v.upper) for v in self.variables]

    @property
    def baseline(self) -> np.ndarray:
        return np.asarray([v.baseline for v in self.variables], dtype=float)

    @property
    def results_dir(self) -> Path:
        """``$TOPLAB_RESULTS_DIR`` if set (e.g. a cluster scratch folder), else ``output.results_dir``."""
        override = os.environ.get("TOPLAB_RESULTS_DIR")
        if override:
            return Path(override).resolve()
        output = self.cfg.get("output", {}) or {}
        directory = Path(output.get("results_dir", output.get("results_directory", "output")))
        return directory if directory.is_absolute() else (self.path.parent / directory).resolve()


def _timeout(cfg: Mapping[str, Any]) -> float | None:
    """``evaluation_timeout_s`` from the optimisation YAML (0 or null disables the limit)."""
    value = cfg.get("evaluation_timeout_s", DEFAULT_EVALUATION_TIMEOUT_S)
    if value is None or float(value) <= 0.0:
        return None
    return float(value)


def load_problem(path: Path | str, evaluator: Any = None,
                 skip_after_discharge_failure: bool = False,
                 size_insulation_internally: bool = False) -> OptimizationProblem:
    """Load an optimisation YAML, its base config, design variables and evaluator.

    ``evaluator`` replaces the real :class:`CandidateEvaluator` (used by tests).
    """
    path = Path(path).resolve()
    with path.open("r", encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream) or {}
    base_rel = (cfg.get("optimization", {}) or {}).get("base_config", cfg.get("base_config"))
    if base_rel is None:
        raise ValueError("Optimization configuration must define base_config.")
    base_config = load_config((path.parent / base_rel).resolve())
    variables = parse_design_variables(cfg.get("design_variables", {}) or {})
    grid = None
    if size_insulation_internally:
        thickness = [v.name for v in variables if v.parameter == "insulation_thickness"]
        if thickness:
            raise ValueError(
                f"Insulation thickness is sized internally and cannot be a design variable "
                f"(remove {thickness}); configure the 'insulation_sizing' section instead.")
        grid = InsulationGrid.from_config(cfg.get("insulation_sizing"))
    if evaluator is None:
        check_packaging_bounds(base_config, variables, grid.t_max if grid is not None else None)
        hold_s, limit = dormancy_limits(base_config, cfg)
        progress = next((bool(cfg[k]["evaluation_progress"]) for k in ("solver", "nsga2")
                         if "evaluation_progress" in (cfg.get(k) or {})), True)
        evaluator = CandidateEvaluator(base_config, variables, limit, hold_s, progress=progress,
                                      skip_after_discharge_failure=skip_after_discharge_failure,
                                      insulation_grid=grid,
                                      evaluation_timeout_s=_timeout(cfg))
    return OptimizationProblem(path, cfg, base_config, variables, evaluator)


def candidate_row(variables: Sequence[DesignVariable], x: Sequence[float],
                  candidate: CandidateResult) -> dict[str, Any]:
    """One flat CSV row: design variables by name, metrics, residuals and status."""
    row: dict[str, Any] = {v.name: float(value) for v, value in zip(variables, x)}
    row.update({name: getattr(candidate, name) for name in OBJECTIVES})
    row.update(physical_residuals(candidate))
    if candidate.t_ins_star is not None:
        row.update({"t_ins_star": candidate.t_ins_star, "sizing_status": candidate.sizing_status,
                    "n_dormancy_evals": candidate.n_dormancy_evals})
    for i, thickness in enumerate(candidate.t_ins_stars, 1):
        row[f"t_ins_star_{i}"] = thickness
        row[f"sizing_status_{i}"] = candidate.tank_sizing_statuses[i - 1]
    if candidate.t_ins_stars or candidate.sizing_status:
        row["sizing_status"] = candidate.sizing_status
        row["n_dormancy_evals"] = candidate.n_dormancy_evals
    for i, onset in enumerate(candidate.vent_onset_s, 1):
        row[f"vent_onset_s_{i}"] = "" if onset is None else onset
        row[f"vent_onset_censored_{i}"] = onset is None
    if candidate.dormancy_complete is not None:
        row["dormancy_complete"] = candidate.dormancy_complete
    row.update({"f_vent": candidate.f_vent, "packaging_feasible": candidate.packaging_feasible,
                "packaging_screened": candidate.packaging_screened,
                "feasible": candidate.feasible, "discharge_failed": candidate.discharge_failed,
                "discharge_failure_consumer": candidate.discharge_failure_consumer,
                "discharge_failure_reason": candidate.discharge_failure_reason,
                "error": candidate.error or ""})
    if candidate.discharge_failed:
        # Blank cells mark quantities that were never computed (not zero results).
        for name in ("eta_vent", "g_dorm", "f_vent"):
            row[name] = ""
        if not candidate.packaging_evaluated:
            for name in ("zeta_p", "g_packaging", "packaging_feasible"):
                row[name] = ""
    return row


def write_rows(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        fieldnames += [key for key in row if key not in fieldnames]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames or ["empty"])
        writer.writeheader()
        writer.writerows(rows)


class RowLogger:
    """Append rows to a CSV as they are produced so a crash loses nothing.

    The file is created (truncating any old one) on the first row, flushed and fsynced after
    every row. If a later row introduces a new column the file is rewritten with the wider header.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._rows: list[Mapping[str, Any]] = []
        self._fieldnames: list[str] = []

    def append(self, row: Mapping[str, Any]) -> None:
        import os
        new = [key for key in row if key not in self._fieldnames]
        self._rows.append(row)
        if new or not self._fieldnames:
            self._fieldnames += new
            write_rows(self.path, self._rows)
            return
        with self.path.open("a", newline="", encoding="utf-8") as stream:
            csv.DictWriter(stream, fieldnames=self._fieldnames).writerow(row)
            stream.flush()
            os.fsync(stream.fileno())
