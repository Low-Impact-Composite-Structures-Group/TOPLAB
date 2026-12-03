"""
General tank system core engine for hydrogen storage analysis.

This module provides the main TankSystem class that can manage any number of tanks
(from 1 to N) with unified integration and inter-tank coupling capabilities.

Author: Dante Raso
"""

import math
import time
import numpy as np
# Matplotlib is not required for core simulation; avoid hard dependency at import time
from CoolProp.CoolProp import PropsSI
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass, field

from toplab.demand import Demand
from toplab.tank_design.tank_shapes import CapsuleTank
from toplab.thermodynamics.isochoric_thermal_model import (
    TRANSIENT_LUMPED,
    InsulatedTankThermalModel,
)
from toplab.materials.insulation_models import insulation_model_from_config
from ..solver import (
    LSODASolver, RK45Solver, RadauSolver, DOP853Solver, BDFSolver, RK4FixedSolver
)
from toplab.thermodynamics.tank_states import IsochoricTankState
from toplab.utilities.output_control import silent_when_quiet
from toplab.dynamics.isochoric_dynamic_models import IsochoricModelSwitcher
from toplab.dynamics.edge_flow import EdgeFlow

from .state_management import MultiTankState, MultiTankResults
from toplab.coupling import EdgeContext, build_coupling
from toplab.solver.stopping import StoppingCriteria
from toplab.network.network import SINK, CouplingEdge
from toplab.fluids.fluid import DEFAULT_COOLPROP_FLUID
from toplab.legacy.flow_physics import FlowPhysics
from toplab.peripheral_components.factory import build_peripheral_component_chain


@dataclass
class TankConfig:
    """Configuration parameters for a single tank."""
    P_INIT: float           # Initial pressure [Pa]
    T_INIT: float           # Initial temperature [K]
    P_VENT: float          # Venting pressure [Pa]
    P_MIN: float           # Minimum pressure [Pa]
    MASS_INIT: Optional[float] = None  # Initial mass [kg] - calculated if None
    scenario: str = "DISCHARGE"        # Tank scenario type
    name: str = "Tank"                 # Tank identifier


@dataclass
class TankSystemConfig:
    """Configuration parameters for the tank system."""
    AMBIENT_TEMPERATURE: float = 298.15  # K
    MISSION_DURATION: Optional[float] = None  # [s]; required before run_analysis
    tanks: List[TankConfig] = None       # Tank configurations
    mission_profile: Any = None          # Mission profile for flow calculations
    minimum_density: float = 5.8         # Stopping density [kg/m³]
    target_density: float = None         # Target density for refuel missions [kg/m³]
    outflow_demands: Dict[int, Demand] = field(default_factory=dict)  # tank_index (0-based) → discharge demand
    inflow_demands: Dict[int, Demand] = field(default_factory=dict)   # tank_index (0-based) → refuel demand
    inspect_consumer_delivery: bool = False

    def __post_init__(self):
        if self.tanks is None:
            self.tanks = []


class TankSystem:
    """
    General tank system for hydrogen storage analysis.

    Can handle any number of tanks (1 to N) with:
    - Unified ODE integration across all tanks
    - Inter-tank coupling through pressure-triggered valves
    - Individual tank scenarios (discharge, refuel, dormancy)
    - Flexible configuration via TankSystemConfig
    """

    @silent_when_quiet
    def __init__(self,
                 tank_geometries: List[CapsuleTank],
                 config: TankSystemConfig,
                 couplings: List[CouplingEdge] = None,
                 analysis_config=None,
                 verbosity: str = "summary"):
        """
        Initialize tank system.

        Args:
            tank_geometries: List of SphericalTank objects (geometry and materials)
            config: TankSystemConfig with tank parameters and scenarios
            couplings: Coupling edges from the Network (optional)
            analysis_config: AnalysisConfig supplying physics, materials and per-tank limits
        """
        self.verbosity = self._normalize_verbosity(verbosity)
        self._ode_progress_interval_s = 60.0
        self._ode_progress_bucket = -1
        self._log_summary("Initializing TankSystem...")

        self.tank_geometries = tank_geometries
        self.config = config
        self.analysis_config = analysis_config
        self.couplings = couplings or []

        # Validate configuration
        if len(tank_geometries) != len(config.tanks):
            raise ValueError(f"Number of tank geometries ({len(tank_geometries)}) must match "
                           f"number of tank configs ({len(config.tanks)})")

        # Initialize system components
        self.tanks = []
        self.thermal_models = []
        self.dynamic_models = []
        self.coupling_valves = []

        # Per-edge flows [kg/s] at the accepted solution points (n_edges x n_points), set by run_analysis
        self.edge_flow_history = np.zeros((0, 0))
        self.discharge_heat_history = np.zeros((0, 0))  # [W], n_tanks x n_points
        self._edge_slices = []   # slice of the state vector owned by each edge

        # Initialize flow physics if configuration is available
        self.flow_physics = None
        if analysis_config is not None:
            physics_config = analysis_config.physics
            if physics_config:
                try:
                    self.flow_physics = FlowPhysics(physics_config)
                    print(f"✓ Flow physics initialized from configuration")
                except Exception as e:
                    raise RuntimeError(
                        f"Failed to initialize flow physics from configuration. "
                        f"Check your 'physics:' section in the YAML file. Error: {e}"
                    ) from e

        # Initialize caching system
        self._cached_tank_properties = {}
        self._min_densities = {}   # Per-tank minimum densities (non-CH2 tanks)
        self._min_pressures = {}   # Per-tank minimum pressures (CH2 tanks)
        self._tank_fluids = {}     # Per-tank fluid type string (upper-cased)
        self._coolprop_fluids = {}  # Per-tank CoolProp fluid name

        # Setup tanks and coupling
        self._setup_tanks()
        self._setup_coupling_rules()

        self._log_summary(
            f"Tank system initialized with {len(self.tanks)} tanks and "
            f"{len(self.coupling_valves)} coupling rules"
        )

    @staticmethod
    def _normalize_verbosity(verbosity: str) -> str:
        level = (verbosity or "summary").strip().lower()
        if level not in {"quiet", "summary", "debug"}:
            return "summary"
        return level

    def _is_quiet(self) -> bool:
        return self.verbosity == "quiet"

    def _is_debug(self) -> bool:
        return self.verbosity == "debug"

    def _log_summary(self, message: str) -> None:
        if not self._is_quiet():
            print(message)

    def _log_debug(self, message: str) -> None:
        if self._is_debug():
            print(message)

    def _log_warning(self, message: str) -> None:
        # Keep warnings visible even in quiet mode.
        print(message)

    def _setup_tanks(self):
        """Setup tanks from provided geometries and configurations."""
        # Setup each tank
        for i, (tank_geom, tank_config) in enumerate(zip(self.tank_geometries, self.config.tanks)):
            tank_properties = self._get_tank_properties(tank_geom, tank_id=f"Tank{i+1}", tank_index=i)
            self._cached_tank_properties[i] = tank_properties
            thermal_model = self._create_thermal_model(tank_properties)
            dynamic_model = IsochoricModelSwitcher(
                scenario=tank_config.scenario,
                p_min=tank_config.P_MIN,
                p_vent=tank_config.P_VENT,
                tank_volume=tank_properties['volume']
            )

            # Determine fluid type and choose the appropriate stopping criterion.
            tank_spec = self.analysis_config.tanks[i] if self.analysis_config else None
            tank_data = tank_spec.geometry_data() if tank_spec else {}
            fluid_type = tank_spec.fluid if tank_spec else ''
            self._tank_fluids[i] = fluid_type
            self._coolprop_fluids[i] = tank_spec.coolprop if tank_spec else DEFAULT_COOLPROP_FLUID

            if fluid_type == 'CH2':
                # CH2: stop when pressure drops to minimum_pressure
                raw_p_min = tank_data.get('minimum_pressure')
                if raw_p_min is None:
                    raise ValueError(
                        f"Tank {i + 1} (CH2): 'minimum_pressure' must be set in operating_limits."
                    )
                self._min_pressures[i] = float(raw_p_min)
                self._min_densities[i] = 0.0  # unused for CH2; keep dict consistent
                tank_properties['minimum_density'] = 0.0
            else:
                # All other fluid types: stop on minimum density
                per_tank_min = None
                raw = tank_data.get('minimum_density')
                if raw is not None:
                    try:
                        per_tank_min = float(raw)
                    except (TypeError, ValueError):
                        pass
                if per_tank_min is None:
                    raise ValueError(
                        f"Tank {i + 1}: 'minimum_density' must be set in the node's stopping_criteria. "
                        "Add 'minimum_density: <value>' under the node's stopping_criteria in your YAML config."
                    )
                self._min_densities[i] = per_tank_min
                tank_properties['minimum_density'] = per_tank_min

            self.tanks.append(tank_geom)
            self.thermal_models.append(thermal_model)
            self.dynamic_models.append(dynamic_model)

    def _extract_mission_profile_data(self) -> dict:
        """Extract mission profile data from system configuration."""
        if not self.config.mission_profile:
            return {}

        try:
            # Import flow types
            from toplab.missions.mission_sections import OutFlow

            # Extract time points and flow rates from mission sections
            times = [0.0]
            flow_rates = [0.0]
            current_time = 0.0

            for section in self.config.mission_profile.sections:
                current_time += section.duration
                times.append(current_time)

                # Find OutFlow rate for this section
                section_flow_rate = 0.0
                for flow in section.fuel_flows:
                    if isinstance(flow, OutFlow):
                        # Get flow rate from mass_flow attribute (use absolute value for positive rate)
                        if isinstance(flow.mass_flow, list):
                            section_flow_rate = abs(flow.mass_flow[0])  # First value for start of section
                        else:
                            section_flow_rate = abs(flow.mass_flow)
                        break

                flow_rates.append(section_flow_rate)

            return {
                'time_s': times,
                'flow_rate_kg_s': flow_rates
            }

        except Exception as e:
            print(f"   WARNING: Failed to extract mission profile: {e}")
            return {}

    def _setup_coupling_rules(self):
        """Build the coupling edges through the edge registry."""
        print(f"\nCOUPLING SETUP:")

        if not self.couplings:
            print("   No couplings specified - tanks operate independently")
        else:
            ctx = EdgeContext(
                minimum_pressures={i: t.P_MIN for i, t in enumerate(self.config.tanks)},
                fluids=self._coolprop_fluids,
                flow_physics=self.flow_physics,
                mission_data=self._extract_mission_profile_data(),
            )
            for edge in self.couplings:
                coupling = build_coupling(edge, ctx)
                if self.config.inspect_consumer_delivery and edge.coupling_type == "proportional_split":
                    from toplab.coupling.proportional_split import ProportionalSplitCoupling
                    if not isinstance(coupling, ProportionalSplitCoupling):
                        raise TypeError("Proportional split edge did not build a proportional split coupling")
                    demand = self.config.outflow_demands.get(edge.source)
                    if demand is None:
                        raise ValueError(f"Proportional split {edge.edge_id!r} has no source demand")
                    coupling.mission_demand = demand
                self.coupling_valves.append(coupling)
                target = "sink" if edge.target == SINK else f"Tank{edge.target+1}"
                print(f"   🔗 {edge.coupling_type} '{edge.edge_id}': Tank{edge.source+1} → {target}")
            print(f"   {len(self.coupling_valves)} coupling rules configured")

        start = 5 * len(self.config.tanks)
        for edge in self.coupling_valves:
            self._edge_slices.append(slice(start, start + edge.n_states))
            start += edge.n_states

    def _calculate_coupling_enthalpy(self, tank_idx: int, multi_state: MultiTankState, edge_flows: List[float]) -> float:
        inflow_edges = [
            {'valve': edge, 'source_tank': edge.source_tank, 'flow_rate': flow}
            for edge, flow in zip(self.coupling_valves, edge_flows)
            if edge.target_tank == tank_idx and flow > 0.0
        ]
        if not inflow_edges:
            return 0.0

        total_inflow = 0.0
        enthalpy_flow = 0.0
        target_state = multi_state.tank_states[tank_idx]

        for inflow_edge in inflow_edges:
            flow_rate = inflow_edge['flow_rate']
            if flow_rate <= 0.0:
                continue

            source_state = multi_state.tank_states[inflow_edge['source_tank']]
            delivered_enthalpy = inflow_edge['valve'].get_delivered_enthalpy(
                source_state,
                target_state,
                flow_rate,
            )
            total_inflow += flow_rate
            enthalpy_flow += flow_rate * delivered_enthalpy

        if total_inflow <= 0.0:
            return 0.0

        return enthalpy_flow / total_inflow

    def tank_properties(self, tank_index: int) -> Dict[str, Any]:
        """Geometry and mass properties computed when the system was built."""
        return self._cached_tank_properties[tank_index]

    def fluid_kind(self, tank_index: int) -> str:
        """Configured fluid label of a tank (e.g. 'CH2', 'CcH2', 'SLH2')."""
        return self._tank_fluids.get(tank_index, '')

    def min_density(self, tank_index: int) -> float:
        """Stopping density [kg/m3] of a tank."""
        return float(self._min_densities[tank_index])

    def _get_tank_properties(self, tank: CapsuleTank, tank_id: str = "Unknown", tank_index: int = -1):
        """Calculate tank properties from SphericalTank geometry.

        Raises:
            ValueError: If tank is None (indicates configuration error)
        """
        if tank is None:
            raise ValueError(
                f"No tank object provided for {tank_id} (index {tank_index}). "
                f"This indicates a configuration error - cannot calculate geometry from None. "
                f"Check that tank was properly initialized before calling this method."
            )

        inner_radius = tank.radius  # Tank internal radius

        # Calculate thicknesses using proper netting analysis and NIST materials FROM CONFIG
        from toplab.tank_design.structural_models import CompositeCylinder, CompositeSphericalEndCap
        import math

        # Get materials from configuration - NO HARDCODED VALUES
        if not self.analysis_config:
            raise RuntimeError("No analysis configuration available - cannot determine materials")

        tank_spec = self.analysis_config.tanks[tank_index]
        tank_id_yaml = tank_spec.node_id
        tank_materials = tank_spec.nist_materials()
        liner_material = tank_materials.get('liner')
        composite_material = tank_materials.get('composite')

        if not liner_material or not composite_material:
            raise RuntimeError(f"Liner or composite material not found in configuration for tank {tank_id_yaml}")

        materials_config = tank_spec.materials
        thickness_liner = materials_config.get('liner', {}).get('thickness', None)
        if thickness_liner is None:
            raise RuntimeError("Liner thickness not specified in configuration")

        insulation_config = materials_config.get('insulation', {})
        thickness_insulation = insulation_config.get('thickness')
        if thickness_insulation is None:
            raise RuntimeError(f"'insulation.thickness' not specified in configuration for tank {tank_id_yaml}")
        thickness_insulation = float(thickness_insulation)

        shell_thickness = insulation_config.get('shell_thickness')
        if shell_thickness is None:
            raise RuntimeError(f"'insulation.shell_thickness' not specified in configuration for tank {tank_id_yaml}")
        shell_thickness = float(shell_thickness)

        # `alpha_shell`/`emissivity_shell` are preferred; the legacy `alpha_amb`/`emissivity`
        # names are still accepted for existing configurations.
        alpha_amb = insulation_config.get('alpha_shell', insulation_config.get('alpha_amb'))
        if alpha_amb is None:
            raise RuntimeError(f"'insulation.alpha_shell' not specified in configuration for tank {tank_id_yaml}")
        alpha_amb = float(alpha_amb)

        emissivity_shell = insulation_config.get('emissivity_shell', insulation_config.get('emissivity'))
        if emissivity_shell is None:
            raise RuntimeError(f"'insulation.emissivity_shell' not specified in configuration for tank {tank_id_yaml}")
        emissivity_shell = float(emissivity_shell)

        # Get design parameters from configuration - NO HARDCODED VALUES
        safety_factor = materials_config.get('safety_margin', None)
        if safety_factor is None:
            raise RuntimeError("Safety margin not specified in configuration")

        # Get design pressure from tank configuration (use passed tank parameter)
        design_pressure = None
        working_pressure = None

        # First try to get from tank object if it has these attributes
        if hasattr(tank, 'venting_pressure'):
            design_pressure = float(tank.venting_pressure)
        if hasattr(tank, 'initial_pressure'):
            working_pressure = float(tank.initial_pressure)

        # If not found in tank object, fall back to the tank spec
        if design_pressure is None or working_pressure is None:
            if tank_index >= 0:
                tank_config = tank_spec.geometry_data()
                if design_pressure is None and 'venting_pressure' in tank_config:
                    design_pressure = float(tank_config['venting_pressure'])
                if working_pressure is None and 'initial_pressure' in tank_config:
                    working_pressure = float(tank_config['initial_pressure'])

        if design_pressure is None:
            raise RuntimeError("Design pressure (venting_pressure) not found in tank configuration")
        if working_pressure is None:
            raise RuntimeError("Working pressure (initial_pressure) not found in configuration")

        # Calculate composite wall thickness using netting analysis for cylindrical+spherical geometry
        # Tank section interface for structural model
        class TankSectionInterface:
            def __init__(self, radius, material):
                self.radius = radius
                self.material = material

        tank_section = TankSectionInterface(inner_radius, composite_material)
        cylinder_model = CompositeCylinder()
        endcap_model = CompositeSphericalEndCap()

        # Size the wall against the configured venting pressure, with the safety factor.
        design_pressure_structural = design_pressure * safety_factor

        # Calculate thickness for both sections
        cylinder_thickness = cylinder_model.compute_thickness(tank_section, design_pressure_structural)
        endcap_thickness = endcap_model.compute_thickness(tank_section, design_pressure_structural)
        thickness_wall = max(cylinder_thickness, endcap_thickness)  # Governing thickness

        # Radii for each layer (inside → outside)
        liner_outer_radius = inner_radius + thickness_liner
        wall_outer_radius = liner_outer_radius + thickness_wall   # = r_structure
        r_structure = wall_outer_radius
        r_shell = r_structure + thickness_insulation              # outer radius of insulation
        r_shell_outer = r_shell + shell_thickness                 # outer radius of outer Al shell

        # Surface areas and volumes
        volume = tank.volume
        inner_surface_area = tank.surface_area
        cylinder_length = tank.cylindrical_section_length
        # A_shell = 2π r_shell L + 4π r_shell² (at the insulation-shell interface)
        outer_surface_area = 2 * math.pi * r_shell * cylinder_length + 4 * math.pi * r_shell ** 2
        outer_volume = (4 / 3) * math.pi * r_shell_outer ** 3 + math.pi * r_shell_outer ** 2 * cylinder_length

        # Layer masses using capsule (cylinder + 2 hemispherical endcaps) geometry
        def _layer_mass(density, r_inner, r_outer):
            cyl = math.pi * (r_outer ** 2 - r_inner ** 2) * cylinder_length
            sph = (4 / 3) * math.pi * (r_outer ** 3 - r_inner ** 3)
            return density * (cyl + sph)

        liner_mass = _layer_mass(liner_material.density, inner_radius, liner_outer_radius)
        wall_mass  = _layer_mass(composite_material.density, liner_outer_radius, wall_outer_radius)
        insulation_model = insulation_model_from_config(insulation_config)
        insulation_mode = str(insulation_config.get('thermal_mode', TRANSIENT_LUMPED)).strip().lower()
        foam_mass  = _layer_mass(insulation_model.density, r_structure, r_shell)
        shell_mass = _layer_mass(liner_material.density, r_shell, r_shell_outer)  # same Al as liner

        dry_mass = liner_mass + wall_mass + foam_mass + shell_mass
        self._log_debug(
            f"\n[{tank_id} Geometry and netting analysis]\n"
            f"  Working pressure: {working_pressure/1e5:.0f} bar; "
            f"venting pressure: {design_pressure/1e5:.0f} bar; "
            f"design pressure: {design_pressure_structural/1e5:.0f} bar "
            f"(SF={safety_factor:.1f})\n"
            f"  Inner radius: {inner_radius:.4f} m; structure radius: {r_structure:.4f} m; "
            f"shell radius: {r_shell:.4f} m; outer radius: {r_shell_outer:.4f} m\n"
            f"  Cylinder length: {cylinder_length:.4f} m (φ={tank.phi:.2f})\n"
            f"  Liner: {liner_material.name}, {thickness_liner*1000:.1f} mm, {liner_mass:.1f} kg\n"
            f"  Wall: {composite_material.name}, {thickness_wall*1000:.1f} mm "
            f"({math.degrees(composite_material.winding_angle):.1f}°), {wall_mass:.1f} kg\n"
            f"  Insulation: {insulation_model.name}, {thickness_insulation*1000:.0f} mm, "
            f"{foam_mass:.1f} kg\n"
            f"  Shell: {liner_material.name}, {shell_thickness*1000:.1f} mm, {shell_mass:.1f} kg\n"
            f"  Total dry mass: {dry_mass:.1f} kg\n"
            f"  Inner/shell areas: {inner_surface_area:.4f}/{outer_surface_area:.4f} m²\n"
            f"  Cylinder/endcap wall thickness: {cylinder_thickness*1000:.1f}/"
            f"{endcap_thickness*1000:.1f} mm (governing: {thickness_wall*1000:.1f} mm)"
        )

        thickness_info = {
            'wall_thickness': thickness_wall,
            'cylinder_thickness': cylinder_thickness,
            'endcap_thickness': endcap_thickness,
            'composite_density': composite_material.density,
            'cylindrical_section_length': cylinder_length,
            'phi': tank.phi,
        }

        return {
            'volume': volume,
            'outer_volume': outer_volume,
            'inner_surface_area': inner_surface_area,
            'outer_surface_area': outer_surface_area,
            'inner_diameter': 2 * inner_radius,
            'outer_diameter': 2 * r_shell_outer,  # true outer envelope (includes shell)
            'inner_radius': inner_radius,
            'r_structure': r_structure,
            'r_shell': r_shell,
            'liner_mass': liner_mass,
            'wall_mass': wall_mass,
            'foam_mass': foam_mass,
            'insulation_model': insulation_model,
            'insulation_mode': insulation_mode,
            'shell_mass': shell_mass,
            'liner_material': liner_material,
            'wall_material': composite_material,
            'shell_material': liner_material,  # outer shell is same Al as liner
            'alpha_amb': alpha_amb,
            'emissivity_shell': emissivity_shell,
            'thickness_wall': thickness_wall,
            **thickness_info,
        }

    def _create_thermal_model(self, tank_properties: Dict[str, float]):
        """Create InsulatedTankThermalModel for a tank from its geometry property dict."""
        return InsulatedTankThermalModel(
            tank_volume=tank_properties['volume'],
            inner_surface_area=tank_properties['inner_surface_area'],
            inner_diameter=tank_properties['inner_diameter'],
            r_structure=tank_properties['r_structure'],
            r_shell=tank_properties['r_shell'],
            cylinder_length=tank_properties['cylindrical_section_length'],
            liner_mass=tank_properties['liner_mass'],
            wall_mass=tank_properties['wall_mass'],
            foam_mass=tank_properties['foam_mass'],
            shell_mass=tank_properties['shell_mass'],
            ambient_temperature=self.config.AMBIENT_TEMPERATURE,
            alpha_amb=tank_properties['alpha_amb'],
            emissivity_shell=tank_properties['emissivity_shell'],
            liner_material=tank_properties['liner_material'],
            wall_material=tank_properties['wall_material'],
            shell_material=tank_properties['shell_material'],
            insulation_model=tank_properties['insulation_model'],
            insulation_mode=tank_properties.get('insulation_mode', TRANSIENT_LUMPED),
        )

    def create_initial_state(self) -> np.ndarray:
        """Create initial state vector for all tanks."""
        print("Creating initial tank system state...")

        state = []

        for i, tank_config in enumerate(self.config.tanks):
            print(f"Tank {i+1}: ", end="")

            if tank_config.MASS_INIT is not None:
                m_init = tank_config.MASS_INIT
                tank_volume = self._cached_tank_properties[i]['volume']
                density_init = m_init / tank_volume
                print(f"  Tank {i+1}: specified mass {m_init:.2f} kg, "
                      f"density {density_init:.2f} kg/m³")
            else:
                density_init = PropsSI("D", "P", tank_config.P_INIT, "T", tank_config.T_INIT, self._coolprop_fluids[i])
                tank_volume = self._cached_tank_properties[i]['volume']
                m_init = density_init * tank_volume
                print(f"  Tank {i+1}: P={tank_config.P_INIT/1e5:.0f} bar, "
                      f"T={tank_config.T_INIT:.1f} K, "
                      f"ρ={density_init:.2f} kg/m³, "
                      f"m={m_init:.2f} kg")

            # State: [mass, T_H2, T_structure, T_insulation, T_shell]
            # Structure starts slightly above H2 and shell starts at ambient.
            # Initialize insulation at the temperature that balances its two
            # half-layer heat flows, avoiding a nonphysical initial storage pulse.
            T_h2_init = tank_config.T_INIT
            T_structure_init = T_h2_init + 0.1
            thermal = self.thermal_models[i]
            T_shell_init = T_structure_init if thermal.is_uninsulated else self.config.AMBIENT_TEMPERATURE
            T_insulation_init = (T_structure_init if thermal.is_uninsulated else
                                 thermal.determine_initial_insulation_temperature(T_structure_init, T_shell_init))
            state.extend([
                m_init,
                T_h2_init,
                T_structure_init,
                T_insulation_init,
                T_shell_init,
            ])

        initial_state = np.array(state)
        print("Initial state summary:")
        for i in range(len(self.config.tanks)):
            idx = 5 * i
            print(f"  {self.config.tanks[i].name}: "
                  f"m={initial_state[idx]:.2f} kg  "
                f"T_H2={initial_state[idx+1]:.1f} K  "
                f"T_struct={initial_state[idx+2]:.1f} K  "
                f"T_ins={initial_state[idx+3]:.1f} K  "
                f"T_shell={initial_state[idx+4]:.1f} K")

        return initial_state

    def ode_system(self, t: float, y: np.ndarray) -> np.ndarray:
        """
        Compute derivatives for the multi-tank system.

        State vector y = [m1, T_H2, T_struct, T_ins, T_shell, ..., mN, T_H2,N, T_struct,N, T_ins,N, T_shell,N].
        Each tank has five state variables.
        """
        return self._rhs(t, y)[0]

    def _rhs(self, t: float, y: np.ndarray):
        """Return ``(dydt, discharge_heat, vent_flow)``; per tank i: iHEX heat requirement [W] and vent rate [kg/s]."""
        # Periodic heartbeat: one print per progress bucket (default every 60 s sim-time)
        progress_bucket = int(max(0.0, t) // self._ode_progress_interval_s)
        if progress_bucket > getattr(self, '_ode_progress_bucket', -1):
            self._ode_progress_bucket = progress_bucket
            lines = [f"t = {t:.1f} s ({t/3600:.3f} h)"]
            for i in range(len(self.tanks)):
                idx_hb = 5 * i
                m_i   = max(float(y[idx_hb]),     1e-9)
                T_i   = max(float(y[idx_hb + 1]), 14.0)
                T_s   = float(y[idx_hb + 2])
                T_ins = float(y[idx_hb + 3])
                T_sh  = float(y[idx_hb + 4])
                rho_i = m_i / max(self.tanks[i].volume, 1e-9)
                try:
                    from toplab.fluids.coolprop_safe import safe_pressure_from_T_rho
                    P_i = safe_pressure_from_T_rho(T_i, rho_i, self._coolprop_fluids[i])
                except Exception:
                    P_i = PropsSI("P", "T", T_i, "Dmass", rho_i, self._coolprop_fluids[i])
                thermal = self.thermal_models[i]
                try:
                    if thermal.is_uninsulated:
                        T_sh = T_ins = T_s
                    Q_amb = thermal.compute_ambient_to_shell_heat_flux(T_sh)
                    if thermal.is_quasi_steady:
                        Q_sh_ins = Q_ins_str = thermal.compute_blanket_heat_flow(T_sh, T_s)
                        T_ins = thermal.reconstruct_insulation_temperature(T_sh, T_s)
                    elif not thermal.is_uninsulated:
                        Q_sh_ins = thermal.compute_shell_to_insulation_heat_flux(T_sh, T_ins)
                        Q_ins_str = thermal.compute_insulation_to_structure_heat_flux(T_ins, T_s)
                    alpha_s = thermal.get_alpha_s(T_i, T_s, P_i)
                    Q_str = alpha_s * thermal.A_in * (T_s - T_i)
                    if thermal.is_uninsulated:
                        heat_str = f"Q_amb={Q_amb:+.1f}W  Q_str-H2={Q_str:+.1f}W (uninsulated)"
                    else:
                        heat_str = (f"Q_amb={Q_amb:+.1f}W  Q_sh-ins={Q_sh_ins:+.1f}W  "
                                    f"Q_ins-str={Q_ins_str:+.1f}W  Q_str-H2={Q_str:+.1f}W")
                except Exception as e:
                    heat_str = f"heat flows unavailable ({e})"
                lines.append(
                    f"  {self.config.tanks[i].name}: "
                    f"T_H2={T_i:.1f}K  T_struct={T_s:.1f}K  T_ins={T_ins:.1f}K  T_shell={T_sh:.1f}K  |  "
                    f"{heat_str}  |  "
                    f"P={P_i/1e5:.1f}bar  ρ={rho_i:.2f}kg/m³"
                )
            self._log_summary("\n".join(lines))

        # Build multi-tank state and compute derivatives
        multi_state = MultiTankState.from_state_vector(
            y[:5 * len(self.tanks)], self.tanks, t, fluids=[self._coolprop_fluids[i] for i in range(len(self.tanks))]
        )

        n_tanks = len(self.tanks)
        dydt = np.zeros(len(y))
        discharge_heat = np.zeros(n_tanks)
        vent_flow = np.zeros(n_tanks)

        edge_rates = self._edge_flow_rates(multi_state, t, y)
        coupling_flows = self._net_coupling_flows(edge_rates)

        for i in range(n_tanks):
            tank_state = multi_state.tank_states[i]

            if tank_state.fuel_mass <= 1.0:
                if not hasattr(self, '_empty_warn_printed'):
                    self._log_warning(f"  WARNING: {self.config.tanks[i].name} approaching empty: "
                                      f"{tank_state.fuel_mass:.2f} kg")
                    self._empty_warn_printed = True
                tank_state.fuel_mass = max(tank_state.fuel_mass, 1.0)

            net_coupling_flow = coupling_flows[i]
            coupling_enthalpy = 0.0
            if net_coupling_flow > 0:
                coupling_enthalpy = self._calculate_coupling_enthalpy(i, multi_state, edge_rates)

            def _as_float(val: Any) -> float:
                if isinstance(val, (list, tuple)):
                    return float(val[0])
                import numpy as _np
                if isinstance(val, _np.ndarray):
                    return float(val.flat[0])
                return float(val)

            edge_flows = []

            mission_inflow = _as_float(self._get_inflow_rate(t, i))
            if mission_inflow > 0.0:
                edge_flows.append(EdgeFlow(
                    mdot=mission_inflow, h=0.0,
                    edge_type='refuel', from_node=-1, to_node=i,
                ))

            mission_outflow = _as_float(self._get_outflow_rate(t, i))
            if mission_outflow > 0.0:
                edge_flows.append(EdgeFlow(
                    mdot=mission_outflow, h=0.0,
                    edge_type='discharge', from_node=i, to_node=-1,
                ))

            coupling_inflow = max(0.0, _as_float(net_coupling_flow))
            if coupling_inflow > 0.0:
                edge_flows.append(EdgeFlow(
                    mdot=coupling_inflow, h=coupling_enthalpy,
                    edge_type='coupling', from_node=-2, to_node=i,
                ))

            coupling_outflow = max(0.0, _as_float(-net_coupling_flow))
            if coupling_outflow > 0.0:
                edge_flows.append(EdgeFlow(
                    mdot=coupling_outflow, h=0.0,
                    edge_type='coupling', from_node=i, to_node=-2,
                ))

            # Thermal derivatives
            Q_structure_to_h2 = self.thermal_models[i].compute_structure_to_h2_heat_flux(t, tank_state)
            dT_structure_dt = self.thermal_models[i].compute_structure_temperature_derivative(t, tank_state)
            dT_insulation_dt = self.thermal_models[i].compute_insulation_temperature_derivative(t, tank_state)
            dT_shell_dt = self.thermal_models[i].compute_shell_temperature_derivative(t, tank_state)

            state_derivatives = self.dynamic_models[i].compute_state_derivatives(
                time=t,
                state=tank_state,
                edge_flows=edge_flows,
                Q_structure_to_h2=Q_structure_to_h2,
                dT_structure_dt=dT_structure_dt,
                dT_insulation_dt=dT_insulation_dt,
                dT_shell_dt=dT_shell_dt,
                Q_discharge=0.0,
                tank_index=i,
            )

            discharge_heat[i] = state_derivatives.discharge_heat_flux
            vent_flow[i] = state_derivatives.vent_flow
            idx = i * 5
            dydt[idx]     = state_derivatives.fuel_mass_derivative
            dydt[idx + 1] = state_derivatives.h2_temperature_derivative
            dydt[idx + 2] = state_derivatives.structure_temperature_derivative
            dydt[idx + 3] = state_derivatives.insulation_temperature_derivative
            dydt[idx + 4] = state_derivatives.shell_temperature_derivative

        for edge, sl in zip(self.coupling_valves, self._edge_slices):
            if edge.n_states:
                dydt[sl] = edge.state_derivatives(t, multi_state.tank_states, y[sl])

        return dydt, discharge_heat, vent_flow

    def _edge_flow_rates(self, multi_state: MultiTankState, t: float, y: np.ndarray) -> List[float]:
        """Mass flow [kg/s, >= 0] through each coupling edge; a pure function of (t, y) and the edge modes."""
        return [max(0.0, float(edge.flow(t, multi_state.tank_states, y[sl])))
                for edge, sl in zip(self.coupling_valves, self._edge_slices)]

    def _net_coupling_flows(self, edge_rates: List[float]) -> Dict[int, float]:
        """Net coupling mass flow per tank (positive = inflow)."""
        net = {i: 0.0 for i in range(len(self.tanks))}
        for edge, flow in zip(self.coupling_valves, edge_rates):
            net[edge.source_tank] -= flow
            if edge.target_tank >= 0:
                net[edge.target_tank] += flow
        return net

    def _gross_coupling_flows(self, edge_rates) -> Dict[int, Dict[str, float]]:
        gross = {i: {'inflow': 0.0, 'outflow': 0.0} for i in range(len(self.tanks))}
        for edge, flow in zip(self.coupling_valves, edge_rates):
            gross[edge.source_tank]['outflow'] += flow
            if edge.target_tank >= 0:
                gross[edge.target_tank]['inflow'] += flow
        return gross

    def _edge_flows_at(self, t: float, y: np.ndarray) -> List[float]:
        multi_state = MultiTankState.from_state_vector(
            y[:5 * len(self.tanks)], self.tanks, t, fluids=[self._coolprop_fluids[i] for i in range(len(self.tanks))]
        )
        return self._edge_flow_rates(multi_state, t, y)

    def _discharge_heat_at(self, t: float, y: np.ndarray) -> List[float]:
        """Per-tank iHEX heat [W] followed by per-tank vent rate [kg/s] at an accepted point."""
        models = [sub for m in self.dynamic_models for sub in (m.single_phase_model, m.two_phase_model)]
        saved = [(m, getattr(m, '_last_config', None)) for m in models]
        for m in models:
            m.stateless_config = True
        try:
            _, heat, vent = self._rhs(t, y)
            return list(heat) + list(vent)
        finally:
            for m, last in saved:
                m.stateless_config = False
                m._last_config = last

    def _mode_switch_event(self, switch):
        """Terminal event for an edge mode switch (a tank pressure crossing a threshold)."""
        from toplab.fluids.coolprop_safe import safe_pressure_from_T_rho
        idx, volume = switch.tank_idx, self._cached_tank_properties[switch.tank_idx]['volume']
        fluid = self._coolprop_fluids[idx]

        def event(t, y):
            return safe_pressure_from_T_rho(float(y[5 * idx + 1]), float(y[5 * idx]) / volume, fluid) - switch.pressure_pa

        event.terminal = True
        event.direction = switch.direction
        return event

    def _get_outflow_rate(self, time: float, tank_index: int) -> float:
        """
        Get outflow (discharge) rate for specific tank at given time based on mission profile.

        Args:
            time: Current time [s]
            tank_index: Tank index (0-based)

        Returns:
            Outflow rate [kg/s] (positive = outflow)
        """
        return self._get_flow_rate(time, tank_index, 'OutFlow')

    def _get_inflow_rate(self, time: float, tank_index: int) -> float:
        """
        Get inflow (refuel) rate for specific tank at given time based on mission profile.

        Args:
            time: Current time [s]
            tank_index: Tank index (0-based)

        Returns:
            Inflow rate [kg/s] (positive = inflow)
        """
        return self._get_flow_rate(time, tank_index, 'InFlow')

    def _get_flow_rate(self, time: float, tank_index: int, flow_type: str) -> float:
        """Mission flow [kg/s, positive] into ('InFlow') or out of ('OutFlow') a tank."""
        demands = self.config.inflow_demands if flow_type == 'InFlow' else self.config.outflow_demands
        demand = demands.get(tank_index)
        return demand.mass_flow(time) if demand is not None else 0.0

    @silent_when_quiet
    def run_analysis(self, solver_method: str = "RK45", solver_config: dict = None) -> MultiTankResults:
        """
        Run complete tank system analysis.

        Args:
            solver_method: ODE solver to use ("RK45", "LSODA", "Radau", etc.)
            solver_config: Optional solver configuration parameters

        Returns:
            MultiTankResults with time series data
        """
        self._log_summary(f"\nStarting TankSystem-based simulation...")
        self._log_summary(f"   Analysis: {getattr(self.config, 'analysis_name', 'Tank System Analysis')}")
        self._log_summary(f"   Tanks: {len(self.tanks)}")
        self._log_summary(f"   Solver: {solver_method}")

        # Reset per-run history dicts so re-runs on the same object start clean

        # Setup solver with configuration parameters
        solver_config = solver_config or {}

        # Extract solver parameters with defaults and ensure proper types
        timestep = float(solver_config.get('time_step', 1.0))  # Default timestep
        rtol = float(solver_config.get('rtol', 1e-6))
        atol = float(solver_config.get('atol', 1e-9))
        max_step = solver_config.get('max_step', None)
        if max_step is not None:
            max_step = float(max_step)

        # Create solver configuration
        solver_params = {
            'timestep': timestep,
            'rtol': rtol,
            'atol': atol,
        }
        if max_step is not None:
            solver_params['max_step'] = max_step

        self._log_summary(f"   Solver parameters: timestep={timestep}s, rtol={rtol:.0e}, atol={atol:.0e}, max_step={max_step}")

        if solver_method == "LSODA":
            self.solver = LSODASolver(**solver_params)
            self.solver.set_ode_function(self.ode_system)
        elif solver_method == "RK45":
            self.solver = RK45Solver(**solver_params)
            self.solver.set_ode_function(self.ode_system)
        elif solver_method == "Radau":
            self.solver = RadauSolver(**solver_params)
            self.solver.set_ode_function(self.ode_system)
        elif solver_method == "DOP853":
            self.solver = DOP853Solver(**solver_params)
            self.solver.set_ode_function(self.ode_system)
        elif solver_method == "BDF":
            self.solver = BDFSolver(**solver_params)
            self.solver.set_ode_function(self.ode_system)
        elif solver_method == "RK4_FIXED":
            self.solver = RK4FixedSolver(**solver_params)
            self.solver.set_ode_function(self.ode_system)
        else:
            raise ValueError(f"Unknown solver method: {solver_method}")

        # Create initial conditions
        y0 = self.create_initial_state()
        initial_tanks = MultiTankState.from_state_vector(
            y0, self.tanks, 0.0, fluids=[self._coolprop_fluids[i] for i in range(len(self.tanks))]
        )
        edge_states = []
        for edge in self.coupling_valves:
            edge_states.extend(edge.initialize(initial_tanks.tank_states))
        y0 = np.concatenate([y0, edge_states])
        track_dormancy = bool(solver_config.get('track_dormancy', False))
        if track_dormancy:
            from toplab.fluids.coolprop_safe import safe_pressure_from_T_rho
            n_tanks = len(self.tanks)
            y0 = np.concatenate([y0, np.zeros(n_tanks)])

            def dormancy_rhs(t, y):
                derivatives, _, vent = self._rhs(t, y)
                derivatives[-n_tanks:] = vent
                return derivatives

            self.solver.set_ode_function(dormancy_rhs)

            def vent_event(i):
                def event(t, y):
                    rho = float(y[5 * i]) / self._cached_tank_properties[i]['volume']
                    return safe_pressure_from_T_rho(float(y[5 * i + 1]), rho,
                                                    self._coolprop_fluids[i]) - self.config.tanks[i].P_VENT
                event.terminal = False
                event.direction = 1
                return event

            vent_events = [vent_event(i) for i in range(n_tanks)]
            # CoolProp's P->density->P round trip is not exact at the threshold.
            initial_venting = [
                event(0.0, y0) >= -1e-12 * max(1.0, abs(self.config.tanks[i].P_VENT))
                for i, event in enumerate(vent_events)
            ]
        else:
            vent_events = []

        # Integration setup - use mission duration from configuration
        if self.config.MISSION_DURATION is None:
            raise ValueError("TankSystemConfig.MISSION_DURATION must be set before running an analysis.")
        duration_seconds = float(self.config.MISSION_DURATION)

        # Optional override (primarily for tests/smoke runs)
        max_simulation_time = solver_config.get('max_simulation_time', None)
        if max_simulation_time is not None:
            duration_seconds = min(duration_seconds, float(max_simulation_time))

        duration_hours = duration_seconds / 3600.0
        t_span = (0.0, duration_seconds)

        self._log_summary("Integration setup:")
        self._log_summary(f"   • Duration: {duration_hours:.3f} hours ({duration_seconds:.0f} seconds)")
        self._log_summary(f"   • Time step: {timestep:.3f}s")
        self._log_summary(f"   • Expected points: {int(duration_seconds / timestep) + 1 if timestep > 0 else 'unknown'}")

        # Run integration
        self._log_summary("Starting ODE integration...")
        start_time = time.time()

        # Reset any stopping flags
        if hasattr(self, '_empty_warn_printed'):
            delattr(self, '_empty_warn_printed')

        # Use solver config parameters instead of hardcoded values
        integration_params = {
            't_span': t_span,
            'y0': y0,
            'rtol': rtol,
            'atol': atol
        }

        # Add max_step only if provided
        if max_step is not None:
            integration_params['max_step'] = max_step
        if self.config.inspect_consumer_delivery:
            if solver_method == "RK4_FIXED":
                raise ValueError("Consumer delivery checks require an adaptive solver with dense output")
            integration_params['dense_output'] = True

        coupled_indices = {index for edge in self.couplings
                           for index in (edge.source, edge.target) if index != SINK}
        ignore_minimum_after = [
            self.config.outflow_demands[i].duration
            if (self.config.inspect_consumer_delivery and i not in coupled_indices
                and i in self.config.outflow_demands)
            else None
            for i in range(len(self.tanks))
        ]
        stopping = StoppingCriteria(
            volumes=[self._cached_tank_properties[i]['volume'] for i in range(len(self.tanks))],
            fluids=[self._coolprop_fluids[i] for i in range(len(self.tanks))],
            is_gas=[self._tank_fluids.get(i, '') == 'CH2' for i in range(len(self.tanks))],
            min_pressures=[self._min_pressures.get(i, 0.0) for i in range(len(self.tanks))],
            min_densities=[self._min_densities.get(i, 0.0) for i in range(len(self.tanks))],
            target_density=self.config.target_density,
            ignore_minimum_after=ignore_minimum_after,
        )
        integration_params['events'] = stopping.events()

        self._log_debug(f"   Solver parameters: timestep={timestep}s, rtol={rtol}, atol={atol}, max_step={max_step}")

        from toplab.solver.hybrid import integrate_with_mode_switches
        t_span_ = integration_params.pop('t_span')
        y0_ = integration_params.pop('y0')
        stop_events = integration_params.pop('events')
        solution = integrate_with_mode_switches(
            self.solver, self.coupling_valves, stop_events, t_span_, y0_,
            switch_event=self._mode_switch_event, edge_flows=self._edge_flows_at,
            extras=self._discharge_heat_at,
            log=self._log_summary, observe_events=vent_events, **integration_params,
        )

        warning = stopping.truncate_if_missed(solution)
        if warning:
            self._log_summary(f"   WARNING: {warning}")
        self.delivery_dense_segments = solution.dense_segments
        if track_dormancy:
            self.dormancy_vented_masses = solution.y[-n_tanks:, -1].copy()
            self.dormancy_vent_onsets = [
                0.0 if initial_venting[i] else next(
                    (float(t) for t in solution.observed_events[i] if t <= solution.t[-1]), None)
                for i in range(n_tanks)
            ]

        elapsed_time = time.time() - start_time
        self._log_summary(f"Integration completed in {elapsed_time:.1f}s")
        self._log_summary(f"   Final time: {solution.t[-1]/3600:.2f} hours")
        self._log_summary(f"   Data points: {len(solution.t)}")

        reasons = stopping.stop_reasons(solution)
        for reason in reasons:
            self._log_summary(f"   {reason}")
        if not reasons:
            self._log_summary("   Mission completed: all tanks ran to the end of the mission profile.")

        for tank_idx, thermal_model in enumerate(self.thermal_models):
            if thermal_model.is_quasi_steady:
                self._log_summary(
                    f"   Tank {tank_idx + 1}: quasi-steady MLI - insulation temperature is algebraically "
                    "reconstructed from shell and structure temperatures, not an integrated state."
                )

        self.edge_flow_history = solution.edge_flows
        n_tanks = len(self.tanks)
        self.discharge_heat_history = solution.extras[:n_tanks]
        self.vent_rate_history = solution.extras[n_tanks:2 * n_tanks]

        # Convert solution to MultiTankState objects
        multi_tank_states = []
        for i in range(len(solution.t)):
            current_time = solution.t[i]

            # Create MultiTankState for this time step
            tank_states = []
            flow_data = []  # Store flow information for this time step

            for tank_idx in range(len(self.tanks)):
                state_idx = tank_idx * 5

                # Create tank state from solution
                tank_state = IsochoricTankState(
                    tank=self.tanks[tank_idx],
                    fuel_mass=solution.y[state_idx, i],
                    h2_temperature=solution.y[state_idx + 1, i],
                    structure_temperature=solution.y[state_idx + 2, i],
                    insulation_temperature=solution.y[state_idx + 3, i],
                    shell_temperature=solution.y[state_idx + 4, i],
                    fluid=self._coolprop_fluids[tank_idx],
                )
                thermal_model = self.thermal_models[tank_idx]
                if thermal_model.is_uninsulated:
                    tank_state.shell_temperature = tank_state.structure_temperature
                    tank_state.insulation_temperature = tank_state.structure_temperature
                elif thermal_model.is_quasi_steady:
                    # Not an integrated state: algebraic mid-blanket temperature for reporting.
                    tank_state.insulation_temperature = thermal_model.reconstruct_insulation_temperature(
                        tank_state.shell_temperature, tank_state.structure_temperature
                    )

                # Recompute derived properties
                tank_state.compute_pressure()
                tank_state.get_hydrogen_properties()

                # Calculate basic flow rates for this time step
                discharge_flow = self._get_outflow_rate(current_time, tank_idx)
                inflow_rate = 0.0  # No inflow for discharge scenario
                outflow_rate = discharge_flow  # Discharge is outflow
                vent_rate = float(self.vent_rate_history[tank_idx, i])

                # Store basic flow data for this tank at this time step (coupling flows calculated later)
                flow_data.append({
                    'inflow_rate': inflow_rate,
                    'outflow_rate': outflow_rate,
                    'vent_rate': vent_rate,
                    'coupling_inflow_rate': 0.0,  # Will be calculated after all tank states are created
                    'coupling_outflow_rate': 0.0
                })

                # Set basic flow attributes on tank state (kg/s)
                tank_state.inflow_rate = inflow_rate
                tank_state.outflow_rate = outflow_rate
                tank_state.vent_rate = vent_rate
                tank_state.coupling_inflow_rate = 0.0
                tank_state.coupling_outflow_rate = 0.0

                tank_states.append(tank_state)

            # Calculate coupling flows now that all tank states are available
            if len(tank_states) > 1:  # Multi-tank system
                # Use gross coupling flows from simulation (tracks inflow/outflow per tank separately)
                gross_flows = self._gross_coupling_flows(solution.edge_flows[:, i])

                # Update flow data with gross coupling flows and set tank state attributes
                for tank_idx in range(len(tank_states)):
                    coupling_inflow = gross_flows[tank_idx]['inflow']
                    coupling_outflow = gross_flows[tank_idx]['outflow']

                    # Update flow_data
                    flow_data[tank_idx]['coupling_inflow_rate'] = coupling_inflow
                    flow_data[tank_idx]['coupling_outflow_rate'] = coupling_outflow

                    # Update tank state attributes (convert to kg/s for consistency)
                    tank_states[tank_idx].coupling_inflow_rate = coupling_inflow
                    tank_states[tank_idx].coupling_outflow_rate = coupling_outflow

            # Create MultiTankState and manually set flow data
            multi_tank_state = MultiTankState(tank_states=tank_states)

            # Set flow rates on individual tank states
            for tank_idx, tank_state in enumerate(tank_states):
                flow_info = flow_data[tank_idx]
                tank_state.inflow_rate = flow_info['inflow_rate']
                tank_state.outflow_rate = flow_info['outflow_rate']
                tank_state.vent_rate = flow_info['vent_rate']
                tank_state.coupling_inflow_rate = flow_info['coupling_inflow_rate']
                tank_state.coupling_outflow_rate = flow_info['coupling_outflow_rate']
            multi_tank_states.append(multi_tank_state)

        # Return results
        return MultiTankResults(
            times=solution.t,
            multi_tank_states=multi_tank_states,
            tank_metadata=[
                {
                    'name': config.name,
                    'tank_id': i,
                    'scenario': config.scenario
                }
                for i, config in enumerate(self.config.tanks)
            ]
        )