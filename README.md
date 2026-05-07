# PSP IEEE 9 Mapping

This project verifies the proportional sharing principle (PSP) mapping from
generator outputs and loads to a generator-load allocation matrix on the IEEE
9-bus system.

## Distilled Task

- Problem: for fixed network parameters, evaluate the mapping
  `(Pg, Pd) -> generator-load allocation matrix`.
- Inputs: balanced generator MW outputs, load MW values, and IEEE 9-bus branch
  parameters.
- Outputs: MW allocation matrix, normalized load-share matrix, normalized
  generator-share matrix, branch-flow signatures, and linearity diagnostics.
- Constraints: lossless DC power flow, no network losses, all snapshots must
  satisfy total generation equals total load.
- Success criteria: row sums equal generator outputs, column sums equal loads,
  the analysis is reproducible, and linear/piecewise-linear claims are tested
  numerically.
- Non-goals: AC-loss tracing, OPF dispatch optimization, and market-clearing
  carbon price modeling.

## Research And Implementation Landscape

- Closest research idea: carbon emission flow tracing follows energy flow
  through the network. Kang, Zhou, Chen, Xu, Xia, and Ji introduced carbon
  emission flow in networks and state that carbon emission flow is concurrent
  with power flow.
- Attached Chinese paper: the unit-load carbon emission flow incidence matrix
  uses `RGk-Li = RG,k-i * PLi / P_sigma_i`, i.e. the load at a node receives the same
  generator mix as the node throughflow under PSP.
- Reusable code/data: MATPOWER/PYPOWER `case9` supplies the standard 9-bus,
  3-generator benchmark. PYPOWER's DC B-matrix construction is reused instead
  of hand-writing the case data.
- Rejected path: the existing COPF `pi[g,d]` variables are not used as PSP
  truth because their constraints only impose row/column conservation unless
  additional network-flow tracing constraints are added.
- Implemented missing layer: branch orientation, PSP transition matrix,
  generator component solve, generator-load matrix, and linearity diagnostics.

Primary references:

- Kang et al., "Carbon Emission Flow in Networks", Scientific Reports 2, 479
  (2012), https://doi.org/10.1038/srep00479
- MATPOWER `case9`, based on Joe H. Chow's 9-bus case.
- PYPOWER `case9`, the Python port of the MATPOWER case data.

## Formula

For a solved DC snapshot, orient every branch by positive active-power flow.
For bus `i`, define throughflow

```text
P_sigma[i] = sum_j P_positive[i,j] + local_load[i]
```

The PSP transition matrix is

```text
T[i,j] = P_positive[i,j] / P_sigma[i]
```

Let `G[n,g]` be the bus-generator injection matrix. Generator components in
bus throughflow are obtained from

```text
(I - T.T) X = G
```

Then the generator-load MW allocation is

```text
A[g,d] = Pd[d] * X[bus(d), g] / P_sigma[bus(d)]
```

This corresponds to the attached paper's unit-load incidence expression.

## Run

From this directory:

```powershell
python -m unittest discover -s tests
$env:PYTHONPATH = "src"
python -m psp_ieee9_mapping.analysis --output-dir outputs --n-random 800
```

Main outputs are written to `outputs/`, including:

- `base_allocation_mw.csv`
- `base_load_share.csv`
- `random_scenarios.csv`
- `affine_fit_global.csv`
- `affine_fit_by_signature.csv`
- `path_curvature_checks.csv`
- `summary.md`
- `generation_shift_G1_D5.png`
- `global_affine_r2_load_share.png`

`references.bib` contains normalized BibTeX records for the attached Zhou et al.
paper and the related Scientific Reports carbon emission flow article.

## Expected Finding

The mapping is not globally linear. It is also not exactly piecewise linear
when regimes are defined only by fixed branch-flow direction. Within a fixed
orientation, branch flows and throughflows are affine in injections, but PSP
uses ratios of those quantities and solves `(I - T.T)^-1`, giving a rational
mapping. Flow reversals add regime boundaries. Under uniform scaling of every
generator and every load, normalized shares stay constant and MW allocations
scale linearly.
