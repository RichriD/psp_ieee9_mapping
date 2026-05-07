from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from psp_ieee9_mapping import load_case9_system, solve_dc_power_flow, trace_psp_allocation


class PSPTracingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.system = load_case9_system()

    def test_base_allocation_conserves_generation_and_load(self) -> None:
        flow = solve_dc_power_flow(self.system, self.system.base_pg_mw, self.system.base_pd_mw)
        trace = trace_psp_allocation(self.system, self.system.base_pg_mw, self.system.base_pd_mw, flow)

        np.testing.assert_allclose(
            trace.allocation_mw.sum(axis=1).to_numpy(),
            np.array([self.system.base_pg_mw[g] for g in self.system.gen_labels]),
            atol=1e-6,
        )
        np.testing.assert_allclose(
            trace.allocation_mw.sum(axis=0).to_numpy(),
            np.array([self.system.base_pd_mw[d] for d in self.system.load_labels]),
            atol=1e-6,
        )
        self.assertLess(trace.validation["throughflow_max_residual_mw"], 1e-6)

    def test_uniform_scaling_keeps_normalized_load_shares(self) -> None:
        traces = []
        for scale in (0.8, 1.0, 1.2):
            pg = {key: value * scale for key, value in self.system.base_pg_mw.items()}
            pd = {key: value * scale for key, value in self.system.base_pd_mw.items()}
            flow = solve_dc_power_flow(self.system, pg, pd)
            traces.append(trace_psp_allocation(self.system, pg, pd, flow))

        np.testing.assert_allclose(
            traces[0].load_share.to_numpy(),
            traces[1].load_share.to_numpy(),
            atol=1e-9,
        )
        np.testing.assert_allclose(
            traces[2].allocation_mw.to_numpy(),
            traces[1].allocation_mw.to_numpy() * 1.2,
            atol=1e-6,
        )

    def test_branch_signature_has_one_entry_per_branch(self) -> None:
        flow = solve_dc_power_flow(self.system, self.system.base_pg_mw, self.system.base_pd_mw)
        self.assertEqual(len(flow.signature()), len(self.system.branch_labels))


if __name__ == "__main__":
    unittest.main()
