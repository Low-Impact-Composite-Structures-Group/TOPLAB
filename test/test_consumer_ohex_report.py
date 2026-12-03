import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from toplab.config.schema import EdgeSpec, JunctionSpec
from toplab.orchestration.system_orchestrator import SystemOrchestrator
from toplab.post.consumer import consumer_ohex_summary, ohex_metrics
from toplab.report.plot_data import figure_to_dataframe
from toplab.report.summary import get_comprehensive_analysis_summary, save_comprehensive_results
from toplab.plotting.multi_tank_plotting import DelftColourPlotter
from toplab.report.plots import generate_single_mission_plots
from test.test_consumer_missions import _config


def test_ohex_metrics_split_sign_crossings():
    metrics = ohex_metrics(np.array([0, 10, 20]), np.array([-1000, 1000, -1000]))
    assert metrics.heating_energy_j == pytest.approx(5000)
    assert metrics.cooling_energy_j == pytest.approx(5000)
    assert metrics.net_energy_j == pytest.approx(0)
    assert metrics.peak_heating_w == pytest.approx(1000)
    assert metrics.peak_cooling_w == pytest.approx(1000)
    with pytest.raises(ValueError, match="strictly increasing"):
        ohex_metrics(np.array([0, 0]), np.array([1, 2]))


def _mixer_config():
    config = _config(separate=True)
    config.junctions.append(JunctionSpec("mix", "mixer"))
    config.edges = [
        EdgeSpec("t1", "discharge", 1, "mix", flow_fraction=0.25),
        EdgeSpec("t2", "discharge", 2, "mix", flow_fraction=0.75),
        EdgeSpec("fc", "discharge", "mix", "fc"),
        EdgeSpec("gt", "discharge", "mix", "gt"),
    ]
    config.missions = [replace(mission, assigned_to_node="mix") for mission in config.missions]
    return config


@pytest.mark.parametrize("topology", ["shared", "separate", "mixer"])
def test_report_and_csv_break_down_each_ohex(tmp_path, topology):
    config = _mixer_config() if topology == "mixer" else _config(separate=topology == "separate")
    config.output.update({"results_directory": str(tmp_path), "save_data": True})
    orchestrator = SystemOrchestrator(config, verbosity="quiet")
    orchestrator.run_simulation(
        solver_config={"rtol": 1e-5, "atol": 1e-8, "max_step": 5, "max_simulation_time": 10}
    )
    run = orchestrator.run_result()
    expected = consumer_ohex_summary(run)
    report = save_comprehensive_results(run)
    text = Path(report).read_text(encoding="utf-8")
    assert "CONSUMER OHEX REQUIREMENTS" in text
    assert "Heating energy [kWh]" in text
    assert "Cooling energy [kWh]" in text
    assert "Peak heating [kW]" in text
    assert "Peak cooling [kW]" in text
    assert "fc OHEX net" in text and "gt OHEX net" in text
    assert "flow-fraction allocations, not separate exchangers" in text

    with (tmp_path / "ohex_summary.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    totals = {row["consumer"]: row for row in rows if row["scope"] == "consumer_total"}
    assert set(totals) == {"fc", "gt"}
    structured = get_comprehensive_analysis_summary(run)
    for consumer, data in expected.items():
        total = data["total"]
        row = totals[consumer]
        assert float(row["net_energy_j"]) == pytest.approx(total.net_energy_j)
        assert float(row["heating_energy_j"]) == pytest.approx(total.heating_energy_j)
        assert float(row["cooling_energy_j"]) == pytest.approx(total.cooling_energy_j)
        assert float(row["peak_heating_w"]) == pytest.approx(total.peak_heating_w)
        assert float(row["peak_cooling_w"]) == pytest.approx(total.peak_cooling_w)
        assert structured["consumer_ohex"][consumer]["total"]["net_energy_j"] == pytest.approx(total.net_energy_j)
        allocated = [r for r in rows if r["scope"] == "tank_allocation" and r["consumer"] == consumer]
        assert len(allocated) == len(data["tanks"])
        assert sum(float(r["net_energy_j"]) for r in allocated) == pytest.approx(total.net_energy_j)
        for r in allocated:
            index = run.network.index_of(int(r["tank_node_id"]))
            assert float(r["heating_energy_j"]) == pytest.approx(data["tanks"][index].heating_energy_j)
            assert float(r["cooling_energy_j"]) == pytest.approx(data["tanks"][index].cooling_energy_j)

    with (tmp_path / "consumer_requirements.csv").open(newline="", encoding="utf-8") as file:
        assert {row["consumer"] for row in csv.DictReader(file)} == {"fc", "gt"}


def test_hex_plot_data_labels_individual_and_net_curves(tmp_path):
    import matplotlib.pyplot as plt

    config = _config()
    orchestrator = SystemOrchestrator(config, verbosity="quiet")
    orchestrator.run_simulation(
        solver_config={"rtol": 1e-5, "atol": 1e-8, "max_step": 5, "max_simulation_time": 10}
    )
    run = orchestrator.run_result()
    run.config.output_plots["heat_exchanger_requirements"] = {"enabled": True}
    run.config.output.update({"results_directory": str(tmp_path), "save_data": True})
    plotter = DelftColourPlotter(analysis_name="test", use_greyscale=False,
                                 enable_multi_tank_overlay=False, output_formats=["png"],
                                 enable_pgf=False)
    figures = generate_single_mission_plots(run, plotter, save_path=str(tmp_path / "evolution.png"))
    series = set().union(*(set(figure_to_dataframe(fig)["series"]) for fig in figures))
    assert {"Net OHEX (all consumers)", "OHEX fc", "OHEX gt", "Net total HEX requirement"} <= series
    with (tmp_path / "evolution_hex_tank1.csv").open(newline="", encoding="utf-8") as file:
        exported = {row["series"] for row in csv.DictReader(file)}
    assert {"Net OHEX (all consumers)", "OHEX fc", "OHEX gt", "Net total HEX requirement"} <= exported
    for fig in figures:
        plt.close(fig)
