"""
Common driver function for multi-tank hydrogen storage analyses.

This module provides a unified execution function for all multi-tank analyses,
eliminating code duplication across driver scripts and ensuring consistent
output formatting.

Author: Dante Raso
"""

from dataclasses import replace
import sys
import time
import os
from contextlib import nullcontext, redirect_stdout, redirect_stderr
from pathlib import Path
from typing import Optional

from toplab.config import AnalysisConfig, MissionSpec, load_config
from toplab.orchestration.system_orchestrator import SystemOrchestrator


def _is_output_silent(config: AnalysisConfig) -> bool:
    return bool(config.output.get('silent', False))


def run_dormancy_check(config: AnalysisConfig, silent: bool = False) -> dict:
    """
    Run a zero-outflow hold from the discharge initial conditions.

    With no loss limit (or a zero limit), require that vent pressure is not reached
    before the end of the hold. A positive limit selects the legacy vent-loss mode.
    Vent mass is integrated from the vent flow, not inferred from tank mass changes.

    Uses ``config.dormancy_check``:
        enabled: bool
        max_step_s: float (solver max step during the hold, default 300)
        duration_h: float (default 12.0)
        maximum_loss_percent: float (optional; positive selects legacy loss mode)

    Returns:
        dict with 'ran' (bool), 'passed' (bool), and 'tanks' (per-tank details),
        or {'ran': False} if the check is disabled.
    """
    dormancy_config = config.dormancy_check or {}
    if not dormancy_config.get('enabled', False):
        return {'ran': False}

    duration_h = float(dormancy_config.get('duration_h', 12.0))
    maximum_loss_percent = float(dormancy_config.get(
        'maximum_loss_percent', dormancy_config.get('maximum_vented_percentage',
        float(dormancy_config.get('maximum_loss_percent_per_hour', 0.0)) * duration_h)))
    if duration_h <= 0.0 or maximum_loss_percent < 0.0:
        raise ValueError("Dormancy duration must be positive and the vent loss limit nonnegative.")
    if str(config.solver.get('method', 'RK45')).upper() == 'RK4_FIXED':
        raise ValueError("Dormancy onset requires an adaptive solver with root-located events; "
                         "RK4_FIXED detects events only at step boundaries.")
    ambient_temperature = config.missions[0].ambient_temperature if config.missions else 288.15

    if not silent:
        print(f"\n{'=' * 80}")
        print(f"DORMANCY VENTING CHECK ({duration_h:.1f} h) - same initial conditions as discharge")
        if maximum_loss_percent > 0.0:
            print(f"Requirement: no more than {maximum_loss_percent:.3f}% of initial fuel mass vented.")
        else:
            print("Requirement: no venting needed before the hold ends.")
        print('=' * 80)

    dormancy_mission = MissionSpec(
        type='dormancy',
        profile='constant_flow',
        ambient_temperature=ambient_temperature,
        assigned_to_node=config.missions[0].assigned_to_node if config.missions else config.tank_ids[0],
        options={'flow_rate': 0.0, 'duration': duration_h * 3600.0},
    )
    dormancy_case = replace(
        config,
        missions=[dormancy_mission],
        output={**config.output, 'save_plots': False, 'save_data': False, 'silent': True},
        dormancy_check=None,
        # Zero-outflow thermal evolution is slow; the mission step cap is unnecessarily fine here.
        solver={**config.solver, 'max_step': float(dormancy_config.get('max_step_s', 300.0)),
                'track_dormancy': True},
    )
    orchestrator = SystemOrchestrator(dormancy_case, verbosity='summary', sizing_config=config)
    results = orchestrator.run_simulation(solver_config=dormancy_case.solver)

    actual_duration_h = float(results.times[-1]) / 3600.0
    complete = actual_duration_h >= duration_h - max(1e-8, duration_h * 1e-9)
    all_tanks_pass = True
    tank_results = []
    for tank_index in range(len(orchestrator.tank_geometries)):
        initial_mass = results.multi_tank_states[0].get_tank_state(tank_index).fuel_mass
        final_mass = results.multi_tank_states[-1].get_tank_state(tank_index).fuel_mass
        vented_mass = float(orchestrator.tank_system.dormancy_vented_masses[tank_index])
        onset_s = orchestrator.tank_system.dormancy_vent_onsets[tank_index]
        if initial_mass <= 0.0 or vented_mass < -1e-9:
            raise RuntimeError("Invalid initial mass or integrated vent mass in dormancy simulation.")
        loss_percent = (
            100.0 * vented_mass / initial_mass
        )
        passed = (loss_percent <= maximum_loss_percent if maximum_loss_percent > 0.0 else
                  onset_s is None or onset_s >= duration_h * 3600.0)
        all_tanks_pass = all_tanks_pass and passed
        tank_results.append({
            'tank_index': tank_index,
            'initial_mass_kg': initial_mass,
            'final_mass_kg': final_mass,
            'vented_mass_kg': vented_mass,
            'loss_percent': loss_percent,
            'vent_onset_s': onset_s,
            'vent_onset_censored': onset_s is None,
            'loss_is_lower_bound': not complete,
            'passed': passed,
        })
        if not silent:
            status = 'PASS' if passed else 'FAIL'
            onset = f"{onset_s / 3600.0:.3f} h" if onset_s is not None else f">= {duration_h:.3f} h"
            print(f"  Tank {tank_index + 1}: vent onset {onset}; vented {vented_mass:.3f} kg "
                  f"({loss_percent:.4f}% of initial mass) - {status}")

    if not complete and any(tank['passed'] for tank in tank_results):
        raise RuntimeError(f"Dormancy simulation stopped early at {actual_duration_h:g} h "
                           f"before the required {duration_h:g} h; some tank outcomes are unknown.")
    if not silent:
        verdict = 'PASS' if all_tanks_pass else 'FAIL'
        print(f"  -> Dormancy venting requirement: {verdict}")

    return {'ran': True, 'passed': all_tanks_pass, 'complete': complete,
            'duration_s': actual_duration_h * 3600.0, 'tanks': tank_results}


def _stdout_context(silent: bool):
    if not silent:
        return nullcontext()
    return open(os.devnull, 'w')


def run_analysis(
    config_path: Path,
    analysis_name: Optional[str] = None,
    show_material_props: bool = False,
    verbose: bool = False,
    verbosity: str = "summary"
) -> dict:
    """
    Execute a multi-tank hydrogen storage analysis.

    This function provides the complete analysis workflow:
    1. Load YAML configuration
    2. Create system orchestrator
    3. Run simulation
    4. Validate results
    5. Generate plots
    6. Save comprehensive results report

    Args:
        config_path: Path to YAML configuration file
        analysis_name: Optional override for analysis display name
        show_material_props: If True, display material property temperature dependence
        verbose: If True, show additional diagnostic information

    Returns:
        dict: Analysis results containing:
            - 'success': bool
            - 'results': simulation results object (if successful)
            - 'validation': validation results dict
            - 'execution_time': total execution time in seconds
            - 'error': error message (if failed)
    """
    start_time = time.time()
    effective_verbosity = "debug" if verbose else (verbosity or "summary")

    # Validate configuration file exists
    if not config_path.exists():
        error_msg = f"ERROR: Configuration file not found: {config_path}"
        print(error_msg)
        return {'success': False, 'error': error_msg}

    # Load configuration
    try:
        config = load_config(config_path)

    except Exception as e:
        error_msg = f"ERROR: Configuration loading failed: {e}"
        print(error_msg)
        return {'success': False, 'error': str(e)}

    silent_output = _is_output_silent(config)
    if silent_output:
        effective_verbosity = "quiet"

    packaging_result = None  # populated below if 'packaging:' block is present

    if not silent_output:
        print("=" * 80)
        if analysis_name:
            print(f"{analysis_name.upper()}")
        print("=" * 80)
        print(f"Loading configuration: {config_path.name}")
        print(f"SUCCESS: Configuration loaded")
        print(f"\nAnalysis Configuration:")
        print(f"  Name: {config.name}")
        print(f"  Description: {config.description}")
        print(f"  Tanks: {len(config.tanks)}")
        print(f"  Mission: {', '.join(m.profile for m in config.missions)}")

    try:
        with _stdout_context(silent_output) as stdout_target:
            stderr_context = redirect_stderr(stdout_target) if silent_output else nullcontext()
            stdout_redirect = redirect_stdout(stdout_target) if silent_output else nullcontext()
            with stdout_redirect, stderr_context:
                if not silent_output:
                    print(f"\nCreating System Orchestrator...")

                setup_start = time.time()
                orchestrator = SystemOrchestrator(config, verbosity=effective_verbosity)
                setup_time = time.time() - setup_start

                if not silent_output:
                    print(f"SUCCESS: Orchestrator created in {setup_time:.2f} seconds")

                if verbose and not silent_output:
                    orchestrator.print_scenario_summary()

                if show_material_props and not silent_output:
                    print(f"\nNIST Material Temperature Dependence:")
                    test_temps = [50, 100, 200, 300]
                    print(f"  Temperature [K]: {' '.join([f'{T:6.0f}' for T in test_temps])}")

                    try:
                        if 'liner' in config.materials:
                            liner = config.materials['liner']
                            liner_cp = [liner.get_specific_heat(T) for T in test_temps]
                            print(f"  Liner Cp [J/kg·K]: {' '.join([f'{cp:6.0f}' for cp in liner_cp])}")

                        if 'composite' in config.materials:
                            composite = config.materials['composite']
                            comp_cp = [composite.get_specific_heat(T) for T in test_temps]
                            print(f"  Composite Cp [J/kg·K]: {' '.join([f'{cp:6.0f}' for cp in comp_cp])}")

                    except Exception as e:
                        print(f"  WARNING: Material property calculation failed: {e}")

                if not silent_output:
                    print(f"\nRUNNING SIMULATION")
                    print("-" * 60)

                sim_start = time.time()
                results = orchestrator.run_simulation()
                sim_time = time.time() - sim_start

                if not silent_output:
                    print(f"SUCCESS: Simulation completed in {sim_time:.2f} seconds")

                validation = orchestrator.validate_results()

                if not silent_output:
                    print(f"\nSIMULATION RESULTS")
                    print("-" * 60)
                    print(f"  Mission Duration: {results.times[-1]:.1f} s ({results.times[-1]/3600:.2f} hours)")
                    print(f"  Data Points: {len(results.times)}")

                    if hasattr(results, 'multi_tank_states') and results.multi_tank_states:
                        initial_multi_state = results.multi_tank_states[0]
                        final_multi_state = results.multi_tank_states[-1]
                        initial_mass = sum(
                            initial_multi_state.get_tank_state(i).fuel_mass
                            for i in range(len(orchestrator.tank_geometries))
                        )
                        final_mass = sum(
                            final_multi_state.get_tank_state(i).fuel_mass
                            for i in range(len(orchestrator.tank_geometries))
                        )
                        fuel_consumed = initial_mass - final_mass

                        print(f"  System Initial Mass: {initial_mass:.2f} kg")
                        print(f"  System Final Mass: {final_mass:.2f} kg")
                        print(f"  System Fuel Consumed: {fuel_consumed:.2f} kg")
                        print(f"  Average Net Fuel Use: {fuel_consumed/results.times[-1]:.6f} kg/s")
                        for tank_index in range(len(orchestrator.tank_geometries)):
                            initial_tank = initial_multi_state.get_tank_state(tank_index)
                            final_tank = final_multi_state.get_tank_state(tank_index)
                            tank_consumed = initial_tank.fuel_mass - final_tank.fuel_mass
                            print(
                                f"  Tank {tank_index + 1}: initial mass={initial_tank.fuel_mass:.2f} kg, "
                                f"final mass={final_tank.fuel_mass:.2f} kg, "
                                f"fuel consumed={tank_consumed:.2f} kg"
                            )
                            print(
                                f"    H2 temperature: {initial_tank.h2_temperature:.1f} → "
                                f"{final_tank.h2_temperature:.1f} K; pressure: "
                                f"{initial_tank.pressure/1e5:.1f} → "
                                f"{final_tank.pressure/1e5:.1f} bar"
                            )

                nofigures = bool(config.output.get('no_figures', False))

                if nofigures:
                    figures = None
                    if not silent_output:
                        print(f"\nSkipping plot generation (output.no_figures=true)")
                else:
                    if not silent_output:
                        print(f"\nGenerating plots...")

                    output_path = config.output.get('plots', {}).get('save_path', 'output/plots')
                    output_dir = Path(output_path)
                    output_dir.mkdir(parents=True, exist_ok=True)

                    save_path = output_dir / f"{config.name.replace(' ', '_')}_evolution.png"
                    figures = orchestrator.generate_plots(save_path=str(save_path))

                    if not silent_output:
                        if figures:
                            print(f"  SUCCESS: Generated {len(figures)} plots")
                            print(f"  Plots saved to: {output_dir}")
                        else:
                            print(f"  WARNING: Plot generation returned no figures")

                if not silent_output:
                    print(f"\nGenerating comprehensive results report...")

                report_file = orchestrator.save_comprehensive_results()
                if not silent_output:
                    print(f"  SUCCESS: Report saved to {report_file}")

                # --- Optional: aft fuselage packaging ---
                packaging_cfg = config.packaging
                packaging_result = None
                if packaging_cfg:
                    if not silent_output:
                        print(f"\nAFT FUSELAGE PACKAGING")
                        print("-" * 60)
                    packaging_result = _run_aft_packaging(
                        orchestrator=orchestrator,
                        packaging_cfg=packaging_cfg,
                        report_file=report_file,
                        config_path=config_path,
                        silent=silent_output,
                    )

                # --- Optional: dormancy venting check ---
                dormancy_result = run_dormancy_check(config, silent=silent_output)

    except Exception as e:
        error_msg = f"ERROR: Analysis execution failed: {e}"
        print(error_msg)
        import traceback
        traceback.print_exc()
        return {'success': False, 'error': str(e)}

    execution_time = time.time() - start_time
    validation_passed = validation.get('overall', False)

    if not silent_output:
        print(f"\nANALYSIS COMPLETE")
        print(f"  Total execution time: {execution_time:.2f} seconds")
        print(f"  Validation: {'PASSED' if validation_passed else 'FAILED'}")

    return {
        'success': True,
        'results': results,
        'validation': validation,
        'execution_time': execution_time,
        'packaging': packaging_result,
        'dormancy': dormancy_result,
    }


# ---------------------------------------------------------------------------
# Aft fuselage packaging helper
# ---------------------------------------------------------------------------

def _run_aft_packaging(
    orchestrator: SystemOrchestrator,
    packaging_cfg: dict,
    report_file: str | None,
    config_path: Path,
    *,
    silent: bool = False,
) -> dict:
    """Run the aft fuselage packaging step and append results to the report.

    Returns a dict with keys ``feasible``, ``placements``, and ``result``.
    """

    from toplab.packaging.aft_placement import (
        AftFuselageDimensions,
        maximize_packaging_compaction,
        plot_aft_placement,
        plot_aft_placement_static,
    )

    # ------------------------------------------------------------------
    # Parse aft-fuselage geometry
    # ------------------------------------------------------------------

    dims_cfg = packaging_cfg.get("aft_fuselage_dimensions", {})

    try:
        dims = AftFuselageDimensions(
            d1=float(dims_cfg["d1"]),
            d2=float(dims_cfg["d2"]),
            d3=float(dims_cfg["d3"]),
            l1=float(dims_cfg["l1"]),
            l2=float(dims_cfg["l2"]),
            l3=float(dims_cfg["l3"]),
            epsilon=float(dims_cfg.get("epsilon", 0.05)),
            psi_1=float(dims_cfg.get("psi_1", 0.0)),
            psi_2=float(dims_cfg.get("psi_2", 0.0)),
        )

    except KeyError as exc:
        if not silent:
            print(
                "  ERROR: Missing required "
                f"aft_fuselage_dimensions key: {exc}"
            )

        return {
            "feasible": False,
            "placements": [],
            "result": None,
        }

    generate_3d_plot = bool(
        packaging_cfg.get("generate_3d_plot", False)
    )

    # ------------------------------------------------------------------
    # Placement-algorithm settings
    # ------------------------------------------------------------------

    placement_cfg = packaging_cfg.get("placement", {})

    max_iterations = int(
        placement_cfg.get("max_iterations", 1000)
    )

    initial_step = float(
        placement_cfg.get("initial_step", 0.10)
    )

    minimum_step = float(
        placement_cfg.get("minimum_step", 0.002)
    )

    step_reduction = float(
        placement_cfg.get("step_reduction", 0.5)
    )

    n_axial_samples = int(
        placement_cfg.get("n_axial_samples", 80)
    )

    n_circumferential_samples = int(
        placement_cfg.get("n_circumferential_samples", 24)
    )

    search_trace = bool(placement_cfg.get("search_trace", False))

    # ------------------------------------------------------------------
    # Gather outer tank dimensions
    # ------------------------------------------------------------------

    outer_radii: list[float] = []
    half_cyl_lengths: list[float] = []

    for i, tank_geom in enumerate(orchestrator.tank_geometries):

        try:
            tank_props = orchestrator.tank_system._get_tank_properties(
                tank_geom,
                f"Tank{i + 1}",
                i,
            )

            outer_radius = (
                float(tank_props["outer_diameter"]) / 2.0
            )

        except Exception:
            outer_radius = float(tank_geom.radius)

            if not silent:
                print(
                    f"  WARNING: Could not compute outer radius "
                    f"for tank {i + 1}; using inner radius as fallback."
                )

        outer_radii.append(outer_radius)

        half_cyl_lengths.append(
            float(tank_geom.cylindrical_section_length) / 2.0
        )

    n_tanks = len(outer_radii)

    # ------------------------------------------------------------------
    # Print input geometry
    # ------------------------------------------------------------------

    if not silent:

        for i in range(n_tanks):

            half_total = (
                outer_radii[i]
                + half_cyl_lengths[i]
            )

            total_outer_length = 2.0 * half_total

            print(
                f"  Tank {i + 1}: "
                f"outer radius = {outer_radii[i]:.3f} m, "
                f"total outer length = "
                f"{total_outer_length:.3f} m"
            )

        print(
            "\nAft dimensions: "
            f"d1={dims.d1} m, "
            f"d2={dims.d2} m, "
            f"d3={dims.d3} m, "
            f"l1={dims.l1} m, "
            f"l2={dims.l2} m, "
            f"l3={dims.l3} m, "
            f"epsilon={dims.epsilon} m, "
            f"psi_1={dims.psi_1} deg, "
            f"psi_2={dims.psi_2} deg"
        )

    # ------------------------------------------------------------------
    # Run placement subroutine
    # ------------------------------------------------------------------

    result = maximize_packaging_compaction(
        outer_radii=outer_radii,
        half_cyl_lengths=half_cyl_lengths,
        dims=dims,
        max_iterations=max_iterations,
        initial_step=initial_step,
        minimum_step=minimum_step,
        step_reduction=step_reduction,
        n_axial_samples=n_axial_samples,
        n_circumferential_samples=n_circumferential_samples,
        search_trace=search_trace and not silent,
    )

    # ------------------------------------------------------------------
    # Print result
    # ------------------------------------------------------------------

    if not silent:

        status = (
            "FEASIBLE"
            if result.feasible
            else "INFEASIBLE"
        )

        print(f"\n  Placement result: {status}")
        print(f"  {result.message}")

        print(f"  zeta_p (compaction fraction): {result.zeta_p:.4f}, with a z_shift of {result.z_shift:.4f} m")

        for p in result.placements:

            x, y, z = p.center
            tx, ty, tz = p.axis

            s_start = p.s_leftmost_pole
            s_end = p.s_rightmost_pole

            if p.feasible:
                viol_str = "OK"
            else:
                viol_str = (
                    f"violation = "
                    f"{p.max_violation:.4f} m"
                )

            print(
                f"    Tank {p.tank_index + 1}: "
                f"centre = "
                f"({x:.3f}, {y:.3f}, {z:.3f}) m, "
                f"axis = "
                f"({tx:.3f}, {ty:.3f}, {tz:.3f}), "
                f"axial extent = "
                f"[{s_start:.3f}, {s_end:.3f}] m, "
                f"{viol_str}"
            )

    # ------------------------------------------------------------------
    # Append packaging section to results report
    # ------------------------------------------------------------------

    if report_file:

        try:
            _append_packaging_report(
                result,
                report_file,
            )

            if not silent:
                print(
                    "\n  Packaging summary appended to: "
                    f"{report_file}"
                )

        except Exception as exc:

            if not silent:
                print(
                    "  WARNING: Could not append "
                    f"packaging report: {exc}"
                )

    # ------------------------------------------------------------------
    # Optional 3-D visualization
    # ------------------------------------------------------------------

    if generate_3d_plot:

        try:
            plot_dir = (
                Path(config_path).parent
                / "output"
                / "plots"
            )
            plot_dir.mkdir(parents=True, exist_ok=True)

            try:
                import matplotlib.pyplot as plt
                with plt.rc_context({"pgf.texsystem": "pdflatex", "pgf.rcfonts": False}):
                    static_fig = plot_aft_placement_static(
                        result, packaging_cfg.get("scene")
                    )
                    try:
                        pgf_path = plot_dir / "aft_placement_3d.pgf"
                        static_fig.savefig(pgf_path, backend="pgf")
                    finally:
                        plt.close(static_fig)
                if not silent:
                    print(f"  Saved 3-D PGF: {pgf_path}")
            except Exception as exc:
                if not silent:
                    print(f"  WARNING: 3-D PGF generation failed: {exc}")

            fig = plot_aft_placement(result)

            plot_dir = (
                Path(config_path).parent
                / "output"
                / "plots"
            )

            plot_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            # Static image.
            png_path = (
                plot_dir
                / "aft_placement_3d.png"
            )

            fig.write_image(
                png_path,
                scale=2,
            )

            # Interactive HTML.
            html_path = (
                plot_dir
                / "aft_placement_3d.html"
            )

            fig.write_html(html_path)

            if not silent:
                print(
                    f"  Saved 3-D plot: {html_path}"
                )

        except Exception as exc:

            if not silent:
                print(
                    "  WARNING: 3-D plot "
                    f"generation failed: {exc}"
                )

    # ------------------------------------------------------------------
    # Return lightweight serialized placement data + complete result object
    # ------------------------------------------------------------------

    return {
        "feasible": result.feasible,
        "placements": [
            {
                "tank_index": p.tank_index,

                # Cartesian rigid-body pose.
                "center": {
                    "x": p.center[0],
                    "y": p.center[1],
                    "z": p.center[2],
                },
                "axis": {
                    "x": p.axis[0],
                    "y": p.axis[1],
                    "z": p.axis[2],
                },

                # Useful derived quantities.
                "s_leftmost_pole": p.s_leftmost_pole,
                "s_rightmost_pole": p.s_rightmost_pole,
                "lateral_offset": p.lateral_offset,

                # Feasibility information.
                "feasible": p.feasible,
                "max_violation": p.max_violation,
            }
            for p in result.placements
        ],
        "result": result,
    }


def _append_packaging_report(result, report_file: str) -> None:
    """Append a packaging summary block to an existing results text report."""
    from toplab.packaging.aft_placement import AftFuselageDimensions

    dims = result.dims
    sep = "=" * 80

    lines = [
        "",
        sep,
        "AFT FUSELAGE PACKAGING",
        sep,
        "",
        "Aft Fuselage Dimensions",
        "-" * 40,
        f"  d1 (aft bulkhead diameter)  : {dims.d1:.4f} m",
        f"  d2 (intermediate diameter)  : {dims.d2:.4f} m",
        f"  d3 (forward tip diameter)   : {dims.d3:.4f} m",
        f"  l1 (cylinder length)        : {dims.l1:.4f} m",
        f"  l2 (first cone length)      : {dims.l2:.4f} m",
        f"  l3 (second cone length)     : {dims.l3:.4f} m",
        f"  epsilon (clearance margin)  : {dims.epsilon:.4f} m",
        f"  psi_1 (first cone angle)    : {dims.psi_1:.4f} deg",
        f"  psi_2 (second cone angle)   : {dims.psi_2:.4f} deg",
        f"  Total aft length            : {dims.total_length:.4f} m",
        "",
        "Tank Placement",
        "-" * 40,
    ]

    for p in result.placements:
        half_total = result.half_outer_lengths[p.tank_index]
        s_start = p.s_leftmost_pole
        s_end = p.s_rightmost_pole
        R_out = result.outer_radii[p.tank_index]
        status = "FEASIBLE" if p.feasible else f"INFEASIBLE (violation = {p.max_violation:.4f} m)"
        lines += [
            f"  Tank {p.tank_index + 1}:",
            f"    Outer radius              : {R_out:.4f} m",
            f"    Total outer length        : {2.0 * half_total:.4f} m",
            f"    s_leftmost_pole           : {s_start:.4f} m",
            f"    s extent                  : [{s_start:.4f}, {s_end:.4f}] m",
            f"    lateral x offset          : {p.lateral_offset:.4f} m",
            f"    Status                    : {status}",
        ]

    lines += [
        "",
        f"Overall result: {'FEASIBLE' if result.feasible else 'INFEASIBLE'}",
        f"Message: {result.message}",
        "",
    ]

    with open(report_file, "a") as fh:
        fh.write("\n".join(lines) + "\n")
