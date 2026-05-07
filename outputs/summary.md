# IEEE 9 PSP mapping analysis summary

## Problem

Given fixed IEEE 9-bus network parameters, map a balanced generation/load
snapshot to a PSP generator-load allocation matrix. The central question is
whether this mapping is linear, piecewise linear, or another functional form.

## Method

1. Solve lossless DC power flow using the PYPOWER/MATPOWER case9 data.
2. Orient each branch by the solved active-power flow direction.
3. Set transition T[i,j] = positive_flow(i,j) / throughflow(i).
4. Solve (I - T.T) X = G, where X[n,g] is the MW component of generator g
   in bus n throughflow and G is the bus-generator injection matrix.
5. Allocate load d at bus n as A[g,d] = Pd[d] * X[n,g] / throughflow(n).

## Base snapshot

Generators: {'G1': 67.0, 'G2': 163.0, 'G3': 85.0}
Loads: {'D5': 90.0, 'D7': 100.0, 'D9': 125.0}
Validation residuals: {'row_max_residual_mw': 0.0, 'col_max_residual_mw': 2.842170943040401e-14, 'throughflow_max_residual_mw': 2.842170943040401e-14, 'transition_row_sum_max': 1.0}

Base allocation MW:

```text
           D5         D7         D9
G1  28.967391   0.000000  38.032609
G2   0.000000  76.032609  86.967391
G3  61.032609  23.967391   0.000000
```

Base load-share matrix:

```text
         D5        D7        D9
G1  0.32186  0.000000  0.304261
G2  0.00000  0.760326  0.695739
G3  0.67814  0.239674  0.000000
```

## Linearity diagnostics

Random scenarios: 800
Distinct branch-flow signatures: 5
Global affine fit min R2 over load-share entries: 0.16030905
Global affine fit max absolute residual: 2.73487551e-01
Fixed-signature affine fit min R2: 0.91979275
Fixed-signature affine fit max absolute residual: 2.60073109e-01
Uniform scaling load-share drift: 3.33066907e-16
Max fixed-signature path second difference: 5.35497115e-04

Most common branch signatures in the random scan:

Signature digits encode branch-flow sign plus one: 0 = negative, 1 = near zero, 2 = positive.

```text
220220020    676
220200020     71
200220020     35
220220022      9
220200022      9
```

## Interpretation

The mapping is not globally affine. Grouping by branch-flow sign pattern improves
the affine fit, but fixed-signature second differences remain nonzero. This is
consistent with the formula: within one fixed orientation, branch flows and
throughflows are affine in injections, but transition entries divide one affine
quantity by another and the inverse (I - T.T)^-1 makes the allocation a rational
function. Flow reversals introduce additional regime boundaries.

A special case is uniform scaling of every generator and every load by the same
factor. Then all transition ratios remain unchanged, normalized load-share
allocations are constant, and MW allocations scale linearly.

## Output files

- base_allocation_mw.csv
- base_load_share.csv
- random_scenarios.csv
- affine_fit_global.csv
- affine_fit_by_signature.csv
- generation_shift_path.csv
- load_shift_path.csv
- path_curvature_checks.csv
- generation_shift_G1_D5.png
- global_affine_r2_load_share.png
