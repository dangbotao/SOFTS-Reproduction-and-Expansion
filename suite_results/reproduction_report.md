# SOFTS Reproduction Report

Generated: 2026-04-16

## Scope

- Main reproduction suite: 48 runs, covering 12 dataset groups x 4 horizons.
- Table 3 ablation suite: 120 runs, covering 6 datasets x 4 horizons x 5 modes.
- Environment: Windows + PowerShell, `conda` env `5020`, single GPU.
- Artifacts:
  - Main summary: [main/summary.md](./main/summary.md)
  - Main structured summary: [main/summary.json](./main/summary.json)
  - Table 3 summary: [table3/summary.md](./table3/summary.md)
  - Table 3 structured summary: [table3/summary.json](./table3/summary.json)

## Main Reproduction

Status:

- Completed: 48/48
- Failed: 0
- Missing: 0
- Close reproduction at the dataset-average level: 12/12 datasets
- Abnormal horizons under the configured Table 6 threshold: 0

Dataset-average comparison:

| Dataset | Paper MSE/MAE | Actual MSE/MAE | abs diff MSE | abs diff MAE | Close |
| --- | --- | --- | --- | --- | --- |
| ETTm1 | 0.393 / 0.402 | 0.400 / 0.407 | 0.007244 | 0.004671 | yes |
| ETTm2 | 0.287 / 0.330 | 0.292 / 0.332 | 0.004785 | 0.002480 | yes |
| ETTh1 | 0.449 / 0.443 | 0.449 / 0.443 | 0.000015 | 0.000365 | yes |
| ETTh2 | 0.373 / 0.400 | 0.379 / 0.404 | 0.006231 | 0.004323 | yes |
| ECL | 0.174 / 0.264 | 0.175 / 0.265 | 0.000888 | 0.001464 | yes |
| Traffic | 0.409 / 0.267 | 0.409 / 0.267 | 0.000265 | 0.000185 | yes |
| Weather | 0.255 / 0.278 | 0.257 / 0.279 | 0.002248 | 0.001211 | yes |
| Solar | 0.229 / 0.256 | 0.232 / 0.258 | 0.002579 | 0.002253 | yes |
| PEMS03 | 0.104 / 0.210 | 0.106 / 0.213 | 0.002194 | 0.003372 | yes |
| PEMS04 | 0.102 / 0.208 | 0.103 / 0.208 | 0.000800 | 0.000095 | yes |
| PEMS07 | 0.086 / 0.184 | 0.088 / 0.186 | 0.002280 | 0.001949 | yes |
| PEMS08 | 0.138 / 0.220 | 0.144 / 0.226 | 0.005519 | 0.005885 | yes |

Main observations:

- The reproduction is strong at the dataset-average level. Every dataset satisfies the planned "close reproduction" rule.
- The closest matches are ETTh1, Traffic, and PEMS04.
- The largest average drifts are still moderate and occur on ETTm1, PEMS08, and ETTh2.
- No horizon crossed the configured Table 6 abnormal-horizon threshold, so the average-level match is not hiding any large single-horizon failure.

Table 9 robustness notes:

- 15 horizon-level points fall outside the paper's reported 5-seed error bars.
- The largest robustness deviation is `ETTm1-720`:
  - paper: `0.466 / 0.447`
  - actual: `0.484 / 0.455`
- Other notable robustness outliers are `ETTm1-336`, `PEMS07-48`, `PEMS03-12`, and `Weather-192`.
- These are still isolated horizon-level deviations; they do not invalidate the main reproduction conclusion because the dataset-average thresholds were all met.

## Table 3 Ablation

Status:

- Completed: 120/120
- Failed: 0
- Missing: 0

Full row-by-row ablation results are in [table3/summary.md](./table3/summary.md). The table below focuses on the most decision-relevant comparison: the best mode per dataset under the reproduced results, versus the best mode implied by the paper averages.

Best-mode comparison:

| Dataset | Paper best mode | Paper best MSE/MAE | Actual best mode | Actual best MSE/MAE | Match |
| --- | --- | --- | --- | --- | --- |
| ETTh2 | Stochastic | 0.373 / 0.400 | Stochastic | 0.379 / 0.404 | yes |
| ECL | Stochastic | 0.174 / 0.264 | Stochastic | 0.175 / 0.265 | yes |
| Traffic | Max | 0.406 / 0.271 | Stochastic | 0.409 / 0.267 | no |
| Weather | Stochastic | 0.255 / 0.278 | Weighted | 0.256 / 0.278 | no |
| Solar | Stochastic | 0.229 / 0.256 | Mean | 0.228 / 0.257 | no |
| PEMS04 | Stochastic | 0.102 / 0.208 | Stochastic | 0.103 / 0.208 | yes |

Mode-ranking observations:

- `Stochastic` remains the strongest overall mode and is the reproduced best mode on ETTh2, ECL, Traffic, and PEMS04.
- `w/o STAR` is consistently the weakest or near-weakest setting on ECL, Traffic, Solar, and PEMS04, which supports the paper's core claim that STAR-style cross-channel interaction matters.
- `Mean` is unexpectedly strongest on Solar in this reproduction.
- `Weighted` is unexpectedly strongest on Weather in this reproduction, and becomes much better than the paper's reported weighted result on several datasets.

Largest Table 3 deviations from the paper averages:

| Dataset | Mode | Paper MSE/MAE | Actual MSE/MAE | abs diff MSE | abs diff MAE |
| --- | --- | --- | --- | --- | --- |
| Traffic | Weighted | 0.440 / 0.292 | 0.410 / 0.275 | 0.029851 | 0.017377 |
| Solar | Weighted | 0.264 / 0.280 | 0.237 / 0.264 | 0.027341 | 0.015706 |
| Weather | Weighted | 0.263 / 0.284 | 0.256 / 0.278 | 0.006909 | 0.005818 |
| Traffic | w/o STAR | 0.442 / 0.281 | 0.449 / 0.285 | 0.006632 | 0.004452 |
| ETTh2 | Stochastic | 0.373 / 0.400 | 0.379 / 0.404 | 0.006231 | 0.004323 |
| Solar | Mean | 0.234 / 0.262 | 0.228 / 0.257 | 0.006077 | 0.005225 |

Interpretation:

- The largest discrepancies are concentrated in the `Weighted` branch, especially on Traffic and Solar. In this reproduction, `Weighted` is much stronger than the paper's reported weighted baseline on those datasets.
- Outside that branch, most Table 3 rows remain close to the paper, typically within a few thousandths to low hundredths.
- The broad qualitative claim is preserved:
  - removing STAR hurts clearly on several datasets,
  - stochastic pooling is still a top-tier choice,
  - the relative ordering between alternative pooling strategies is somewhat sensitive in our implementation, especially for `Weighted`.

## Final Assessment

- Main reproduction: successful.
- Table 3 ablation reproduction: successful in terms of execution completeness and broad trend recovery.
- Most reliable headline:
  - the baseline SOFTS reproduction is close to the paper across all 12 dataset groups;
  - STAR is useful, and `w/o STAR` is generally worse;
  - `Stochastic` remains a robust choice, but the `Weighted` ablation is the least paper-aligned branch in this reproduction.

## Recommended Citation Targets

If you need to quote results quickly:

- Main reproduction summary: [main/summary.md](./main/summary.md)
- Table 3 ablation summary: [table3/summary.md](./table3/summary.md)
- This report: [reproduction_report.md](./reproduction_report.md)
