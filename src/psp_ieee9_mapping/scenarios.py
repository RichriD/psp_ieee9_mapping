from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .case9 import Case9System


@dataclass(frozen=True)
class Scenario:
    name: str
    pg_mw: dict[str, float]
    pd_mw: dict[str, float]
    parameter: float | None = None


def uniform_scale_path(
    system: Case9System,
    scales: Iterable[float],
) -> list[Scenario]:
    scenarios = []
    for scale in scales:
        scenarios.append(
            Scenario(
                name=f"uniform_scale_{scale:.4f}",
                pg_mw={key: float(value) * float(scale) for key, value in system.base_pg_mw.items()},
                pd_mw={key: float(value) * float(scale) for key, value in system.base_pd_mw.items()},
                parameter=float(scale),
            )
        )
    return scenarios


def generation_shift_path(
    system: Case9System,
    shifts_mw: Iterable[float],
    *,
    from_gen: str = "G2",
    to_gen: str = "G1",
) -> list[Scenario]:
    scenarios = []
    for shift in shifts_mw:
        pg = dict(system.base_pg_mw)
        pg[to_gen] = float(pg[to_gen]) + float(shift)
        pg[from_gen] = float(pg[from_gen]) - float(shift)
        if min(pg.values()) <= 0.0:
            continue
        scenarios.append(
            Scenario(
                name=f"generation_shift_{shift:.4f}",
                pg_mw=pg,
                pd_mw=dict(system.base_pd_mw),
                parameter=float(shift),
            )
        )
    return scenarios


def load_shift_path(
    system: Case9System,
    shifts_mw: Iterable[float],
    *,
    from_load: str = "D9",
    to_load: str = "D5",
) -> list[Scenario]:
    scenarios = []
    for shift in shifts_mw:
        pd = dict(system.base_pd_mw)
        pd[to_load] = float(pd[to_load]) + float(shift)
        pd[from_load] = float(pd[from_load]) - float(shift)
        if min(pd.values()) <= 0.0:
            continue
        scenarios.append(
            Scenario(
                name=f"load_shift_{shift:.4f}",
                pg_mw=dict(system.base_pg_mw),
                pd_mw=pd,
                parameter=float(shift),
            )
        )
    return scenarios


def random_balanced_scenarios(
    system: Case9System,
    n: int,
    *,
    seed: int = 20260506,
    total_range_mw: tuple[float, float] = (240.0, 420.0),
    concentration: float = 45.0,
) -> list[Scenario]:
    """Sample balanced generator and load snapshots near the case9 base mix."""

    rng = np.random.default_rng(seed)
    gen_labels = list(system.gen_labels)
    load_labels = list(system.load_labels)
    base_pg = np.array([system.base_pg_mw[label] for label in gen_labels], dtype=float)
    base_pd = np.array([system.base_pd_mw[label] for label in load_labels], dtype=float)
    gen_alpha = np.maximum(base_pg / base_pg.sum() * concentration, 1.5)
    load_alpha = np.maximum(base_pd / base_pd.sum() * concentration, 1.5)

    scenarios: list[Scenario] = []
    attempts = 0
    while len(scenarios) < n and attempts < n * 50:
        attempts += 1
        total = float(rng.uniform(*total_range_mw))
        gen_share = rng.dirichlet(gen_alpha)
        load_share = rng.dirichlet(load_alpha)
        pg_values = total * gen_share
        pd_values = total * load_share

        if any(
            pg_values[idx] < system.gen_pmin_mw[label] - 1e-9
            or pg_values[idx] > system.gen_pmax_mw[label] + 1e-9
            for idx, label in enumerate(gen_labels)
        ):
            continue

        scenarios.append(
            Scenario(
                name=f"random_{len(scenarios):04d}",
                pg_mw={label: float(pg_values[idx]) for idx, label in enumerate(gen_labels)},
                pd_mw={label: float(pd_values[idx]) for idx, label in enumerate(load_labels)},
            )
        )

    if len(scenarios) < n:
        raise RuntimeError(f"Could only generate {len(scenarios)} feasible random scenarios out of {n}.")
    return scenarios
