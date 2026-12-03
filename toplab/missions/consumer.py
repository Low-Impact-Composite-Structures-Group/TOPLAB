"""Time-dependent inlet requirements for a discharge consumer."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np


@dataclass(frozen=True)
class RequirementProfile:
    """A positive constant or linearly interpolated CSV profile in SI units."""

    times: np.ndarray
    values: np.ndarray

    def at(self, time_s: float) -> float:
        return float(np.interp(time_s, self.times, self.values))

    @classmethod
    def from_parameters(
        cls, params: Mapping[str, Any], name: str, duration: float
    ) -> "RequirementProfile":
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("Consumer mission duration must be finite and positive")
        constant_key = f"target_{name}_{'Pa' if name == 'pressure' else 'K'}"
        file_key = f"{name}_csv_file"
        column_key = f"{name}_column"
        constant = params.get(constant_key)
        column = params.get(column_key)
        path = params.get(file_key) or (params.get("csv_file") if column is not None else None)
        if constant is not None:
            if path is not None or column is not None:
                raise ValueError(f"{name}: specify either {constant_key} or a CSV profile")
            value = float(constant)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{constant_key} must be finite and positive")
            return cls(np.array([0.0, duration]), np.array([value, value]))

        if not path or not column:
            raise ValueError(f"{name}: provide {constant_key}, or {file_key} and {column_key}")
        with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            headers = reader.fieldnames or []
            time_column = "Time [s]" if "Time [s]" in headers else "Time [hr]"
            if time_column not in headers or column not in headers:
                raise ValueError(f"{path}: expected 'Time [s]' or 'Time [hr]' and {column!r} columns")
            scale = 1.0 if time_column == "Time [s]" else 3600.0
            rows = [(float(row[time_column]) * scale, float(row[column]))
                    for row in reader if any(row.values())]
        if len(rows) < 2:
            raise ValueError(f"{path}: at least two requirement samples are required")
        samples = np.asarray(rows, dtype=float)
        times, values = samples[:, 0], samples[:, 1]
        if (not np.isfinite(samples).all() or np.any(np.diff(times) <= 0)
                or np.any(values <= 0) or times[0] != 0.0 or times[-1] < duration):
            raise ValueError(
                f"{path}: requirements must be finite and positive, with strictly increasing "
                f"times covering 0 to {duration:g} s"
            )
        return cls(times, values)


@dataclass(frozen=True)
class ConsumerRequirements:
    pressure: RequirementProfile
    temperature: RequirementProfile

    @classmethod
    def from_parameters(cls, params: Mapping[str, Any], duration: float) -> "ConsumerRequirements":
        return cls(
            pressure=RequirementProfile.from_parameters(params, "pressure", duration),
            temperature=RequirementProfile.from_parameters(params, "temperature", duration),
        )
