from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd

from .case9 import Case9System, PowerFlowResult, solve_dc_power_flow

MW_TOL = 1e-7


@dataclass
class PSPTraceResult:
    """PSP generator-load allocation for one solved power-flow snapshot."""

    allocation_mw: pd.DataFrame
    load_share: pd.DataFrame
    gen_share: pd.DataFrame
    generator_node_factor: pd.DataFrame
    bus_component_mw: pd.DataFrame
    throughflow_mw: pd.Series
    transition: pd.DataFrame
    directed_branch_mw: pd.DataFrame
    validation: dict[str, float]
    branch_signature: tuple[int, ...]


def trace_psp_allocation(
    system: Case9System,
    pg_mw: Mapping[str, float],
    pd_mw: Mapping[str, float],
    flow: PowerFlowResult | None = None,
    *,
    tol: float = MW_TOL,
) -> PSPTraceResult:
    """Trace generator-load MW allocation using proportional sharing.

    The transition entry i->j is the positive branch flow from bus i to bus j
    divided by bus i throughflow. Throughflow is outgoing branch flow plus
    local load, which is equivalent to local generation plus incoming flow for
    a balanced lossless DC snapshot.
    """

    if flow is None:
        flow = solve_dc_power_flow(system, pg_mw, pd_mw)

    buses = list(system.bus_labels)
    bus_index = {bus: idx for idx, bus in enumerate(buses)}
    gens = list(system.gen_labels)
    loads = list(system.load_labels)

    directed = np.zeros((len(buses), len(buses)), dtype=float)
    for label, signed_flow in flow.branch_flow_mw.items():
        from_bus, to_bus = flow.branch_endpoints[label]
        value = float(signed_flow)
        if value > tol:
            directed[bus_index[from_bus], bus_index[to_bus]] += value
        elif value < -tol:
            directed[bus_index[to_bus], bus_index[from_bus]] += -value

    local_load = np.zeros(len(buses), dtype=float)
    for label in loads:
        local_load[bus_index[system.load_bus[label]]] += float(pd_mw[label])

    injection = np.zeros((len(buses), len(gens)), dtype=float)
    for col, label in enumerate(gens):
        injection[bus_index[system.gen_bus[label]], col] += float(pg_mw[label])

    throughflow = directed.sum(axis=1) + local_load
    transition = np.zeros_like(directed)
    active = throughflow > tol
    transition[active, :] = directed[active, :] / throughflow[active, None]

    matrix = np.eye(len(buses), dtype=float) - transition.T
    try:
        bus_component = np.linalg.solve(matrix, injection)
    except np.linalg.LinAlgError:
        bus_component = np.linalg.lstsq(matrix, injection, rcond=None)[0]

    bus_component[np.abs(bus_component) < 1e-10] = 0.0
    if np.min(bus_component) < -1e-6:
        raise ValueError("PSP solve produced materially negative generator components.")
    bus_component = np.maximum(bus_component, 0.0)

    allocation = np.zeros((len(gens), len(loads)), dtype=float)
    for col, load_label in enumerate(loads):
        bus = system.load_bus[load_label]
        row = bus_index[bus]
        if throughflow[row] <= tol:
            continue
        allocation[:, col] = float(pd_mw[load_label]) * bus_component[row, :] / throughflow[row]

    pg_vec = np.array([float(pg_mw[label]) for label in gens], dtype=float)
    pd_vec = np.array([float(pd_mw[label]) for label in loads], dtype=float)
    load_share = np.divide(
        allocation,
        pd_vec[None, :],
        out=np.zeros_like(allocation),
        where=pd_vec[None, :] > tol,
    )
    gen_share = np.divide(
        allocation,
        pg_vec[:, None],
        out=np.zeros_like(allocation),
        where=pg_vec[:, None] > tol,
    )
    generator_node_factor = np.divide(
        bus_component.T,
        pg_vec[:, None],
        out=np.zeros((len(gens), len(buses)), dtype=float),
        where=pg_vec[:, None] > tol,
    )

    row_residual = float(np.max(np.abs(allocation.sum(axis=1) - pg_vec)))
    col_residual = float(np.max(np.abs(allocation.sum(axis=0) - pd_vec)))
    through_residual = float(np.max(np.abs(bus_component.sum(axis=1) - throughflow)))
    transition_row_max = float(np.max(transition.sum(axis=1))) if transition.size else 0.0

    return PSPTraceResult(
        allocation_mw=pd.DataFrame(allocation, index=gens, columns=loads),
        load_share=pd.DataFrame(load_share, index=gens, columns=loads),
        gen_share=pd.DataFrame(gen_share, index=gens, columns=loads),
        generator_node_factor=pd.DataFrame(generator_node_factor, index=gens, columns=buses),
        bus_component_mw=pd.DataFrame(bus_component, index=buses, columns=gens),
        throughflow_mw=pd.Series(throughflow, index=buses, name="throughflow_mw"),
        transition=pd.DataFrame(transition, index=buses, columns=buses),
        directed_branch_mw=pd.DataFrame(directed, index=buses, columns=buses),
        validation={
            "row_max_residual_mw": row_residual,
            "col_max_residual_mw": col_residual,
            "throughflow_max_residual_mw": through_residual,
            "transition_row_sum_max": transition_row_max,
        },
        branch_signature=flow.signature(tol=tol),
    )
