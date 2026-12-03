"""Consumer delivery checks and ideal heat-exchanger duties."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from CoolProp.CoolProp import PropsSI
from scipy.integrate import trapezoid

from toplab.demand import outflow_demand
from toplab.missions.mission_sections import OutFlow


@dataclass(frozen=True)
class ConsumerDelivery:
    consumer: Any
    first_failure_s: float | None
    minimum_pressure_margin_pa: float | None
    sample_interval_s: float
    mass_delivery_complete: bool


def _consumers(run):
    groups = {}
    for tank_index, streams in run.streams.items():
        for stream in streams:
            if stream.consumer is not None:
                groups.setdefault(stream.consumer, []).append((tank_index, stream))
    return groups


def _dense_states(run, times):
    segments = run.tank_system.delivery_dense_segments
    if not segments:
        raise RuntimeError("Consumer delivery requires dense integration output")
    values = np.empty((5 * len(run.tank_geometries), len(times)))
    filled = np.zeros(len(times), dtype=bool)
    for start, end, solution in segments:
        selected = (times >= start) & (times <= end) & ~filled
        if np.any(selected):
            values[:, selected] = solution(times[selected])[:values.shape[0]]
            filled[selected] = True
    if not filled.all():
        raise RuntimeError("Dense solution does not cover all consumer delivery sample times")
    return values


def consumer_sample_times(run, sample_interval_s: float = 1.0) -> np.ndarray:
    if sample_interval_s <= 0 or not np.isfinite(sample_interval_s):
        raise ValueError("Consumer delivery sample interval must be finite and positive")
    end = float(run.results.times[-1])
    groups = _consumers(run)
    grid = np.append(np.arange(0.0, end, sample_interval_s), end)
    breakpoints = []
    for entries in groups.values():
        stream = entries[0][1]
        breakpoints.extend((stream.requirements.pressure.times,
                            stream.requirements.temperature.times,
                            np.cumsum([section.duration for section in stream.mission.sections])))
    return np.unique(np.concatenate([
        grid, np.asarray(run.results.times), *[x[(x >= 0) & (x <= end)] for x in breakpoints]
    ]))


def _tank_pressures(run, times, groups):
    states = _dense_states(run, times)
    pressures = {}
    for i in {i for entries in groups.values() for i, _ in entries}:
        rho = states[5 * i] / run.tank_geometries[i].volume
        temperature = states[5 * i + 1]
        if np.any(rho <= 0) or np.any(temperature <= 0):
            raise ValueError(f"Tank {i + 1} has invalid state during consumer delivery check")
        pressure = np.atleast_1d(PropsSI("P", "T", temperature, "Dmass", rho,
                                         run.config.tanks[i].coolprop))
        if not np.isfinite(pressure).all():
            raise ValueError(f"Tank {i + 1} pressure calculation failed during consumer delivery check")
        pressures[i] = pressure
    return pressures


def _available_pressure(run, entries, pressures):
    available = np.min([pressures[i] for i, _ in entries], axis=0)
    mixer = run.network.mixers.get(entries[0][1].supply_node)
    if mixer is not None and mixer.outlet_pressure is not None:
        available = np.minimum(available, mixer.outlet_pressure)
    return available


def _has_remaining_demand(mission, end_time):
    start = 0.0
    for section in mission.sections:
        end = start + section.duration
        flow = next((f for f in section.fuel_flows if isinstance(f, OutFlow)), None)
        if flow is not None and end > end_time + 1e-8:
            samples = np.abs(np.atleast_1d(np.asarray(flow.mass_flow, dtype=float)))
            if samples.size == 1:
                if samples[0] > 0:
                    return True
            else:
                progress = max(0.0, (end_time - start) / section.duration)
                positions = np.linspace(0.0, 1.0, samples.size)
                if (np.interp(progress, positions, samples) > 0
                        or np.any(samples[positions > progress] > 0)):
                    return True
        start = end
    return False


def assess_delivery(run, sample_interval_s: float = 1.0) -> dict:
    """Check pressure at a uniform grid and at all pressure-profile breakpoints.

    Heat exchangers are ideal and have unlimited heating/cooling capacity. Pressure
    cannot be increased by these exchangers. The grid bounds the temporal resolution
    of the check; it is not a continuous-time proof between samples.
    """
    groups = _consumers(run)
    if not groups:
        return {}
    times = consumer_sample_times(run, sample_interval_s)
    pressures = _tank_pressures(run, times, groups)

    outcomes = {}
    for consumer, entries in groups.items():
        stream = entries[0][1]
        required = np.interp(times, stream.requirements.pressure.times, stream.requirements.pressure.values)
        available = _available_pressure(run, entries, pressures)
        demand = outflow_demand(stream.mission)
        active = np.array([demand.mass_flow(t) > 0.0 for t in times])
        fluids = {run.config.tanks[i].coolprop for i, _ in entries}
        if len(fluids) != 1:
            raise ValueError(f"Consumer {consumer!r}: mixed supply fluids are not supported")
        if active.any():
            temperature = np.interp(times[active], stream.requirements.temperature.times,
                                    stream.requirements.temperature.values)
            enthalpy = np.atleast_1d(PropsSI("Hmass", "T", temperature, "P",
                                            required[active], next(iter(fluids))))
            if not np.isfinite(enthalpy).all():
                raise ValueError(f"Consumer {consumer!r}: invalid required temperature/pressure state")
        margins = available - required
        failed = np.flatnonzero(active & (margins < 0))
        first = float(times[failed[0]]) if failed.size else None
        minimum = float(np.min(margins[active])) if active.any() else None
        complete = first is None and not _has_remaining_demand(stream.mission, float(times[-1]))
        outcomes[consumer] = ConsumerDelivery(consumer, first, minimum, sample_interval_s, complete)
    return outcomes


def consumer_heat_duties(run, times=None) -> dict:
    """Signed ideal oHEX duties [W] per consumer and contributing tank."""
    groups = _consumers(run)
    if not groups:
        return {}
    times = np.asarray(run.results.times if times is None else times, dtype=float)
    states = _dense_states(run, times)
    duties = {}
    enthalpies = {}
    for consumer, entries in groups.items():
        stream = entries[0][1]
        fluids = {run.config.tanks[i].coolprop for i, _ in entries}
        if len(fluids) != 1:
            raise ValueError(f"Consumer {consumer!r}: mixed supply fluids are not supported")
        fluid = fluids.pop()
        demand = outflow_demand(stream.mission)
        rate = np.array([demand.mass_flow(float(t)) for t in times])
        inlet_h = np.zeros(len(times))
        for i, part in entries:
            if i not in enthalpies:
                temperature = states[5 * i + 1]
                density = states[5 * i] / run.tank_geometries[i].volume
                quality = np.atleast_1d(PropsSI("Q", "T", temperature, "Dmass", density, fluid))
                two_phase = (quality >= 0) & (quality <= 1)
                h = np.empty(len(times))
                if two_phase.any():
                    h[two_phase] = PropsSI("Hmass", "T", temperature[two_phase], "Q",
                                           np.ones(np.count_nonzero(two_phase)), fluid)
                if (~two_phase).any():
                    h[~two_phase] = PropsSI("Hmass", "T", temperature[~two_phase],
                                            "Dmass", density[~two_phase], fluid)
                if not np.isfinite(h).all():
                    raise ValueError(f"Tank {i + 1}: unable to calculate outlet enthalpy")
                enthalpies[i] = h
            inlet_h += part.fraction * enthalpies[i]
        p = np.interp(times, stream.requirements.pressure.times, stream.requirements.pressure.values)
        temp = np.interp(times, stream.requirements.temperature.times, stream.requirements.temperature.values)
        target_h = np.atleast_1d(PropsSI("Hmass", "T", temp, "P", p, fluid))
        if not np.isfinite(target_h).all():
            raise ValueError(f"Consumer {consumer!r}: unable to calculate target enthalpy")
        duties[consumer] = {
            i: rate * part.fraction * (target_h - inlet_h) for i, part in entries
        }
    return duties


def consumer_heat_energy_by_tank(run) -> dict:
    """Signed oHEX energy [J] integrated on the consumer requirement grid."""
    times = consumer_sample_times(run)
    duties = consumer_heat_duties(run, times)
    energy = {}
    for by_tank in duties.values():
        for tank_index, values in by_tank.items():
            energy[tank_index] = energy.get(tank_index, 0.0) + float(np.trapz(values, times))
    return energy


@dataclass(frozen=True)
class OhexMetrics:
    """Signed net energy and non-negative heating/cooling requirements in SI units."""

    net_energy_j: float
    heating_energy_j: float
    cooling_energy_j: float
    peak_heating_w: float
    peak_cooling_w: float


def ohex_metrics(times: np.ndarray, duty: np.ndarray) -> OhexMetrics:
    """Integrate signed, piecewise-linear duty, splitting intervals at zero crossings."""
    times = np.asarray(times, dtype=float)
    duty = np.asarray(duty, dtype=float)
    if (times.ndim != 1 or duty.ndim != 1 or len(times) != len(duty) or not len(times)
            or not np.isfinite(times).all() or not np.isfinite(duty).all()
            or np.any(np.diff(times) <= 0)):
        raise ValueError("oHEX metrics require matching finite arrays with strictly increasing times")
    crossing = ((duty[:-1] < 0) & (duty[1:] > 0)) | ((duty[:-1] > 0) & (duty[1:] < 0))
    indices = np.flatnonzero(crossing)
    zero_times = (times[indices] - duty[indices] * (times[indices + 1] - times[indices])
                  / (duty[indices + 1] - duty[indices]))
    integration_times = np.sort(np.concatenate((times, zero_times)))
    interpolated = np.interp(integration_times, times, duty)
    heating = float(trapezoid(np.maximum(interpolated, 0), integration_times))
    cooling = float(trapezoid(np.maximum(-interpolated, 0), integration_times))
    return OhexMetrics(
        net_energy_j=heating - cooling,
        heating_energy_j=heating,
        cooling_energy_j=cooling,
        peak_heating_w=float(max(0.0, np.max(duty))),
        peak_cooling_w=float(max(0.0, -np.min(duty))),
    )


def consumer_ohex_summary(run) -> dict:
    """Return each consumer's total and fraction-allocated tank oHEX metrics."""
    if not _consumers(run):
        return {}
    times = consumer_sample_times(run)
    duties = consumer_heat_duties(run, times)
    return {
        consumer: {
            "total": ohex_metrics(times, sum(by_tank.values())),
            "tanks": {tank_index: ohex_metrics(times, duty)
                      for tank_index, duty in by_tank.items()},
        }
        for consumer, by_tank in duties.items()
    }


def consumer_histories(run) -> tuple[np.ndarray, dict]:
    """Sampled required flow, inlet conditions, available pressure and ideal oHEX duty."""
    groups = _consumers(run)
    if not groups:
        return np.array([]), {}
    times = consumer_sample_times(run)
    pressures = _tank_pressures(run, times, groups)
    duties = consumer_heat_duties(run, times)
    histories = {}
    for consumer, entries in groups.items():
        stream = entries[0][1]
        demand = outflow_demand(stream.mission)
        histories[consumer] = {
            "requested_mass_flow_kg_s": np.array([demand.mass_flow(t) for t in times]),
            "required_temperature_K": np.interp(
                times, stream.requirements.temperature.times, stream.requirements.temperature.values),
            "required_pressure_Pa": np.interp(
                times, stream.requirements.pressure.times, stream.requirements.pressure.values),
            "available_pressure_Pa": _available_pressure(run, entries, pressures),
            "ideal_ohex_duty_W": sum(duties[consumer].values()),
        }
    return times, histories
