from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Mapping

import numpy as np
from pypower.api import case9, ext2int
from pypower.idx_brch import F_BUS, T_BUS
from pypower.idx_bus import BUS_I, BUS_TYPE, PD, REF
from pypower.idx_gen import GEN_BUS, PG, PMAX, PMIN
from pypower.makeBdc import makeBdc

MW_TOL = 1e-7


@dataclass
class Case9System:
    """Static IEEE 9-bus metadata in external bus numbering."""

    base_mva: float
    raw_case: dict
    bus_labels: tuple[int, ...]
    branch_labels: tuple[str, ...]
    branch_endpoints: tuple[tuple[int, int], ...]
    gen_labels: tuple[str, ...]
    gen_bus: dict[str, int]
    gen_pmin_mw: dict[str, float]
    gen_pmax_mw: dict[str, float]
    load_labels: tuple[str, ...]
    load_bus: dict[str, int]
    base_pg_mw: dict[str, float]
    base_pd_mw: dict[str, float]
    ref_bus: int


@dataclass
class PowerFlowResult:
    """Lossless DC power-flow result for one dispatch/load snapshot."""

    theta_rad: dict[int, float]
    branch_flow_mw: dict[str, float]
    branch_endpoints: dict[str, tuple[int, int]]
    net_injection_mw: dict[int, float]

    def signature(self, tol: float = 1e-7) -> tuple[int, ...]:
        """Return the branch-flow sign pattern in branch-label order."""

        signs = []
        for label in self.branch_flow_mw:
            value = self.branch_flow_mw[label]
            if value > tol:
                signs.append(1)
            elif value < -tol:
                signs.append(-1)
            else:
                signs.append(0)
        return tuple(signs)


def load_case9_system() -> Case9System:
    """Load MATPOWER/PYPOWER case9 and expose a balanced base snapshot."""

    raw = case9()
    raw["bus"] = raw["bus"].astype(float, copy=True)
    raw["gen"] = raw["gen"].astype(float, copy=True)
    raw["branch"] = raw["branch"].astype(float, copy=True)

    base_mva = float(raw["baseMVA"])
    bus_labels = tuple(int(bus) for bus in raw["bus"][:, BUS_I])
    ref_rows = np.where(raw["bus"][:, BUS_TYPE] == REF)[0]
    ref_bus = int(raw["bus"][int(ref_rows[0]), BUS_I]) if len(ref_rows) else bus_labels[0]

    branch_endpoints = tuple(
        (int(row[F_BUS]), int(row[T_BUS])) for row in raw["branch"]
    )
    branch_labels = tuple(
        f"L{idx + 1}_{i}_{j}" for idx, (i, j) in enumerate(branch_endpoints)
    )

    gen_labels = tuple(f"G{idx + 1}" for idx in range(raw["gen"].shape[0]))
    gen_bus = {
        label: int(raw["gen"][idx, GEN_BUS]) for idx, label in enumerate(gen_labels)
    }
    gen_pmin = {
        label: float(raw["gen"][idx, PMIN]) for idx, label in enumerate(gen_labels)
    }
    gen_pmax = {
        label: float(raw["gen"][idx, PMAX]) for idx, label in enumerate(gen_labels)
    }

    load_rows = [idx for idx, row in enumerate(raw["bus"]) if float(row[PD]) > MW_TOL]
    load_labels = tuple(f"D{int(raw['bus'][idx, BUS_I])}" for idx in load_rows)
    load_bus = {
        label: int(raw["bus"][idx, BUS_I]) for idx, label in zip(load_rows, load_labels)
    }
    base_pd = {
        label: float(raw["bus"][idx, PD]) for idx, label in zip(load_rows, load_labels)
    }

    base_pg_values = raw["gen"][:, PG].astype(float).copy()
    total_load = sum(base_pd.values())
    slack_gen_idx = 0
    for idx, row in enumerate(raw["gen"]):
        if int(row[GEN_BUS]) == ref_bus:
            slack_gen_idx = idx
            break
    base_pg_values[slack_gen_idx] += total_load - float(np.sum(base_pg_values))
    base_pg = {
        label: float(base_pg_values[idx]) for idx, label in enumerate(gen_labels)
    }

    return Case9System(
        base_mva=base_mva,
        raw_case=raw,
        bus_labels=bus_labels,
        branch_labels=branch_labels,
        branch_endpoints=branch_endpoints,
        gen_labels=gen_labels,
        gen_bus=gen_bus,
        gen_pmin_mw=gen_pmin,
        gen_pmax_mw=gen_pmax,
        load_labels=load_labels,
        load_bus=load_bus,
        base_pg_mw=base_pg,
        base_pd_mw=base_pd,
        ref_bus=ref_bus,
    )


def solve_dc_power_flow(
    system: Case9System,
    pg_mw: Mapping[str, float],
    pd_mw: Mapping[str, float],
    *,
    balance_tol: float = 1e-6,
) -> PowerFlowResult:
    """Solve a lossless DC flow for a prescribed balanced snapshot."""

    _validate_snapshot(system, pg_mw, pd_mw, balance_tol)

    mpc = copy.deepcopy(system.raw_case)
    mpc["bus"] = mpc["bus"].astype(float, copy=True)
    mpc["gen"] = mpc["gen"].astype(float, copy=True)
    mpc["branch"] = mpc["branch"].astype(float, copy=True)

    mpc["bus"][:, PD] = 0.0
    bus_row_by_label = {int(row[BUS_I]): idx for idx, row in enumerate(mpc["bus"])}
    for load_label, value in pd_mw.items():
        bus = system.load_bus[load_label]
        mpc["bus"][bus_row_by_label[bus], PD] += float(value)

    for idx, gen_label in enumerate(system.gen_labels):
        mpc["gen"][idx, PG] = float(pg_mw[gen_label])

    internal = ext2int(mpc)
    bus = internal["bus"]
    gen = internal["gen"]
    branch = internal["branch"]
    base_mva = float(internal["baseMVA"])
    order = internal["order"]["bus"]
    i2e = order["i2e"].astype(int)
    e2i = order["e2i"]

    bbus, bf, pbusinj, pfinj = makeBdc(base_mva, bus, branch)
    bbus = bbus.toarray() if hasattr(bbus, "toarray") else np.asarray(bbus)
    bf = bf.toarray() if hasattr(bf, "toarray") else np.asarray(bf)
    pbusinj = np.asarray(pbusinj).reshape(-1)
    pfinj = np.asarray(pfinj).reshape(-1)

    n_bus = bus.shape[0]
    pbus = np.zeros(n_bus, dtype=float)
    for row in gen:
        pbus[int(row[GEN_BUS])] += float(row[PG]) / base_mva
    pbus -= bus[:, PD].astype(float) / base_mva

    if abs(float(np.sum(pbus))) > balance_tol / base_mva:
        raise ValueError(f"DC snapshot is not balanced after conversion: {sum(pbus) * base_mva:.8f} MW")

    ref = int(e2i[system.ref_bus])
    keep = [idx for idx in range(n_bus) if idx != ref]
    theta = np.zeros(n_bus, dtype=float)
    rhs = pbus[keep] - pbusinj[keep]
    theta[keep] = np.linalg.solve(bbus[np.ix_(keep, keep)], rhs)

    flow_mw = (bf @ theta + pfinj) * base_mva
    theta_by_bus = {int(i2e[idx]): float(value) for idx, value in enumerate(theta)}
    net_injection = {int(i2e[idx]): float(pbus[idx] * base_mva) for idx in range(n_bus)}

    branch_flow = {}
    branch_endpoints = {}
    for idx, label in enumerate(system.branch_labels):
        from_bus = int(i2e[int(branch[idx, F_BUS])])
        to_bus = int(i2e[int(branch[idx, T_BUS])])
        branch_flow[label] = float(flow_mw[idx])
        branch_endpoints[label] = (from_bus, to_bus)

    return PowerFlowResult(
        theta_rad=theta_by_bus,
        branch_flow_mw=branch_flow,
        branch_endpoints=branch_endpoints,
        net_injection_mw=net_injection,
    )


def _validate_snapshot(
    system: Case9System,
    pg_mw: Mapping[str, float],
    pd_mw: Mapping[str, float],
    balance_tol: float,
) -> None:
    missing_gens = set(system.gen_labels) - set(pg_mw)
    missing_loads = set(system.load_labels) - set(pd_mw)
    if missing_gens or missing_loads:
        raise KeyError(f"Missing generators {sorted(missing_gens)} or loads {sorted(missing_loads)}")

    total_gen = sum(float(pg_mw[label]) for label in system.gen_labels)
    total_load = sum(float(pd_mw[label]) for label in system.load_labels)
    if abs(total_gen - total_load) > balance_tol:
        raise ValueError(f"Generation and load must balance: {total_gen:.8f} != {total_load:.8f} MW")

    for label in system.gen_labels:
        value = float(pg_mw[label])
        if value < -MW_TOL:
            raise ValueError(f"{label} has negative output {value:.8f} MW")
    for label in system.load_labels:
        value = float(pd_mw[label])
        if value < -MW_TOL:
            raise ValueError(f"{label} has negative load {value:.8f} MW")
