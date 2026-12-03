import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from toplab.config import ConfigError, parse_config
from toplab.coupling.proportional_split import ProportionalSplitCoupling
from toplab.demand import PiecewiseDemand, SumDemand
from toplab.missions.consumer import RequirementProfile
from toplab.orchestration.system_orchestrator import SystemOrchestrator
from toplab.post.consumer import assess_delivery, consumer_heat_duties
from toplab.post.hex import calculate_ohex_requirements
from toplab.report.consumer import export_consumer_history
from toplab.solver.stopping import StoppingCriteria


ROOT = Path(__file__).resolve().parents[1]


def _config(separate=False):
    raw = yaml.safe_load(
        (ROOT / "examples/single_tank_cch2/single_tank_cch2_config.yaml").read_text()
    )
    tank = raw["network"]["nodes"][0]
    raw["network"]["nodes"] = [tank]
    if separate:
        second = copy.deepcopy(tank)
        second["node_id"] = 2
        raw["network"]["nodes"].append(second)
    raw["network"]["nodes"] += [
        {"node_id": "fc", "type": "sink"},
        {"node_id": "gt", "type": "sink"},
    ]
    raw["network"]["edges"] = [
        {"edge_id": "fc", "connection_type": "discharge",
         "participants": {"source": 1, "target": "fc"}},
        {"edge_id": "gt", "connection_type": "discharge",
         "participants": {"source": 2 if separate else 1, "target": "gt"}},
    ]
    raw.pop("mission", None)
    raw["missions"] = [
        {"type": "discharge", "profile": "constant_flow", "assigned_to_node": source,
         "consumer": name, "flow_rate": rate, "duration": 30,
         "parameters": {"target_temperature_K": temperature, "target_pressure_Pa": pressure}}
        for name, source, rate, temperature, pressure in [
            ("fc", 1, 0.001, 433.15, 150000),
            ("gt", 2 if separate else 1, 0.002, 200, 200000),
        ]
    ]
    return parse_config(raw)


def test_constant_and_csv_requirement_profiles(tmp_path):
    profile = tmp_path / "pressure.csv"
    profile.write_text("Time [s],Pressure [Pa]\n0,100000\n15,200000\n30,100000\n")
    req = RequirementProfile.from_parameters(
        {"pressure_csv_file": str(profile), "pressure_column": "Pressure [Pa]"},
        "pressure", 30,
    )
    assert req.at(7.5) == pytest.approx(150000)
    assert req.at(15) == pytest.approx(200000)
    with pytest.raises(ValueError, match="covering"):
        RequirementProfile.from_parameters(
            {"pressure_csv_file": str(profile), "pressure_column": "Pressure [Pa]"},
            "pressure", 31,
        )
    with pytest.raises(ValueError, match="positive"):
        RequirementProfile.from_parameters({"target_pressure_Pa": -1}, "pressure", 30)
    profile.write_text("Time [hr],Pressure [Pa]\n0,100000\n0.5,200000\n1,100000\n")
    req = RequirementProfile.from_parameters(
        {"csv_file": str(profile), "pressure_column": "Pressure [Pa]"}, "pressure", 3600
    )
    assert req.at(900) == pytest.approx(150000)


@pytest.mark.parametrize("separate", [False, True])
def test_tank_consumer_routing_and_mass_conservation(separate):
    orchestrator = SystemOrchestrator(_config(separate), verbosity="quiet")
    demands = orchestrator.tank_system.config.outflow_demands
    assert demands[0].mass_flow(10) == pytest.approx(0.001 if separate else 0.003)
    if separate:
        assert demands[1].mass_flow(10) == pytest.approx(0.002)
    assert sum(d.mass_flow(10) for d in demands.values()) == pytest.approx(0.003)


def test_missing_consumer_edge_is_rejected():
    config = _config()
    config.edges.pop()
    with pytest.raises(ConfigError, match="exactly one discharge edge"):
        SystemOrchestrator(config, verbosity="quiet")


def test_uncoupled_tank_minimum_can_be_ignored_after_its_last_demand():
    stopping = StoppingCriteria([1.0], ["Hydrogen"], [False], [0.0], [1.0],
                                ignore_minimum_after=[10.0])
    event = stopping.events()[0]
    state_below_minimum = np.array([0.5, 300.0, 0.0, 0.0, 0.0])
    assert event(9.0, state_below_minimum) < 0
    assert event(11.0, state_below_minimum) > 0


def test_proportional_coupling_uses_summed_consumer_demand():
    coupling = ProportionalSplitCoupling(0, 1, 0.1)
    coupling.mission_demand = SumDemand([
        PiecewiseDemand([10.0], [[0.001, 0.003]]),
        PiecewiseDemand([10.0], [[0.002]]),
    ])
    assert coupling._get_source_discharge_rate(5.0) == pytest.approx(0.004)
    assert coupling.calculate_flow_rate(5.0, []) == pytest.approx(0.0004)
    assert coupling.calculate_flow_rate(11.0, []) == 0.0


def test_short_run_checks_pressure_and_computes_signed_branch_heat(tmp_path):
    config = _config()
    config.missions[1].parameters["target_pressure_Pa"] = 1e9
    orchestrator = SystemOrchestrator(config, verbosity="quiet")
    result = orchestrator.run_simulation(
        solver_config={"rtol": 1e-5, "atol": 1e-8, "max_step": 5, "max_simulation_time": 10}
    )
    assert orchestrator.delivery["gt"].first_failure_s == pytest.approx(0)
    assert orchestrator.delivery["fc"].first_failure_s is None
    assert not orchestrator.delivery["fc"].mass_delivery_complete

    # Restore a physical target to exercise the ideal heating/cooling calculation.
    config.missions[1].parameters["target_pressure_Pa"] = 200000
    orchestrator = SystemOrchestrator(config, verbosity="quiet")
    orchestrator.run_simulation(
        solver_config={"rtol": 1e-5, "atol": 1e-8, "max_step": 5, "max_simulation_time": 10}
    )
    run = orchestrator.run_result()
    duties = consumer_heat_duties(run)
    summed = duties["fc"][0] + duties["gt"][0]
    assert calculate_ohex_requirements(run) == pytest.approx(summed)
    assert duties["fc"][0][0] > 0
    assert duties["gt"][0][0] > 0
    assert run.results.times[-1] == pytest.approx(10)
    path = export_consumer_history(run, tmp_path)
    with path.open(newline="") as file:
        import csv
        rows = list(csv.DictReader(file))
    assert {row["consumer"] for row in rows} == {"fc", "gt"}
    assert float(rows[0]["required_temperature_K"]) == pytest.approx(433.15)
    assert float(rows[0]["requested_mass_flow_kg_s"]) == pytest.approx(0.001)
    assert float(rows[0]["ideal_ohex_duty_W"]) == pytest.approx(duties["fc"][0][0])


def test_pressure_check_samples_profile_knots_and_inactive_consumer(monkeypatch):
    mission = SimpleNamespace(sections=[])
    profile = RequirementProfile(np.array([0.0, 15.0, 30.0]), np.array([1e5, 2e5, 1e5]))
    temperature = RequirementProfile(np.array([0.0, 30.0]), np.array([200.0, 200.0]))
    stream = SimpleNamespace(
        consumer="gt", mission=mission, fraction=1, supply_node=1,
        requirements=SimpleNamespace(pressure=profile, temperature=temperature),
    )
    run = SimpleNamespace(
        streams={0: [stream]}, results=SimpleNamespace(times=np.array([0.0, 30.0])),
        tank_geometries=[SimpleNamespace(volume=1)],
        config=SimpleNamespace(tanks=[SimpleNamespace(coolprop="Hydrogen")]),
        network=SimpleNamespace(mixers={}),
        tank_system=SimpleNamespace(delivery_dense_segments=[
            (0.0, 30.0, lambda t: np.vstack([np.ones(len(t)), np.ones(len(t)) * 300,
                                              np.zeros((3, len(t)))]))
        ]),
    )
    monkeypatch.setattr("toplab.post.consumer.PropsSI", lambda *args: np.full(31, 175000.0))
    monkeypatch.setattr("toplab.post.consumer.outflow_demand",
                        lambda _: SimpleNamespace(mass_flow=lambda t: 0 if t < 10 else 1))
    outcome = assess_delivery(run)["gt"]
    assert outcome.first_failure_s == 12
    assert outcome.minimum_pressure_margin_pa == pytest.approx(-25000)
