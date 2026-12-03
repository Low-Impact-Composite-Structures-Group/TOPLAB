"""Export sampled consumer requirements and ideal conditioning duties."""

import csv
from dataclasses import asdict
from pathlib import Path

from toplab.post.consumer import consumer_histories


def export_consumer_history(run, output_dir: Path) -> Path:
    times, histories = consumer_histories(run)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "consumer_requirements.csv"
    fields = ("requested_mass_flow_kg_s", "required_temperature_K", "required_pressure_Pa",
              "available_pressure_Pa", "ideal_ohex_duty_W")
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["time_s", "consumer", *fields])
        for consumer, data in histories.items():
            for i, t in enumerate(times):
                writer.writerow([t, consumer, *(data[field][i] for field in fields)])
    return path


def export_ohex_summary(run, output_dir: Path, summary: dict) -> Path:
    """Write one total row per consumer plus its tank-allocated contributions."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "ohex_summary.csv"
    fields = ("net_energy_j", "heating_energy_j", "cooling_energy_j",
              "peak_heating_w", "peak_cooling_w")
    descriptions = {sink.node_id: sink.options.get("description", "") for sink in run.config.sinks}
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["consumer", "consumer_description", "scope",
                                                  "tank_node_id", *fields])
        writer.writeheader()
        for consumer, metrics in summary.items():
            common = {"consumer": consumer, "consumer_description": descriptions.get(consumer, "")}
            writer.writerow({**common, "scope": "consumer_total", "tank_node_id": "",
                             **asdict(metrics["total"])})
            for index, tank_metrics in metrics["tanks"].items():
                writer.writerow({**common, "scope": "tank_allocation",
                                 "tank_node_id": run.network.tank_ids[index],
                                 **asdict(tank_metrics)})
    return path
