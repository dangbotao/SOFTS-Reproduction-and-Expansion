# Stage 1 Analysis and Next-Step Plan

This document records the intermediate analysis after the Stage 1 ETT screening. It explains why the project narrowed from many SOFTS variants to a decomposition-centered direction.

It is an intermediate research note. Final conclusions should be read from:

```text
suite_results/focused_full_subset/conclusion.md
suite_results/final_report/report.md
```

## 1. Stage 1 Summary

Stage 1 compared original SOFTS with several structural variants on ETT datasets.

Scope:

```text
datasets: ETTh1 / ETTh2 / ETTm1 / ETTm2
pred_len: 96 / 336
seeds: 2021 / 2022 / 2023
```

Key observation:

```text
Decomposition-SOFTS was the only candidate with positive average MSE improvement.
Gated-STAR was stable, but its average MSE improvement was not clearly positive.
Multi-Scale Patch-SOFTS degraded most strongly.
No new scheme passed both preset criteria:
  average relative MSE improvement > 0
  win-rate >= 60%
```

Detailed results:

```text
suite_results/ett_stage1/summary.md
suite_results/ett_stage1_conclusion.md
```

## 2. Interpretation

The Stage 1 results suggest that the main bottleneck was probably not inside STAR itself.

SOFTS first compresses each channel's full lookback window into a single variate token, then uses STAR to model cross-channel interaction. If useful temporal structure is already lost before STAR, making STAR internally more complex may not help much.

This explains the observed pattern:

- `Decomposition-SOFTS` improved average MSE because it addresses temporal structure before STAR.
- `Gated-STAR` was relatively safe, but did not clearly solve the main bottleneck alone.
- `Multi-Core`, `Hierarchical STAR`, and `Block AttnRes` mainly modify channel-side or depth-side interaction, so they were not the strongest first-order fixes on ETT.
- `Multi-Scale Patch-SOFTS` may have disrupted SOFTS's original inductive bias by mixing temporal patch tokens with variate interaction without a strong temporal encoder.
- `Consistent-Pooling STAR` may have removed useful stochastic regularization from the original pooling design.

## 3. Directions to Stop, Keep, or Defer

### Stop as main directions

These schemes did not show enough promise in Stage 1:

```text
Multi-Scale Patch-SOFTS
Consistent-Pooling STAR
Hierarchical STAR
```

### Defer as secondary candidates

These ideas may still be useful in other settings, but were not strong enough to lead the next round:

```text
Multi-Core Routed STAR
Block AttnRes-SOFTS
```

### Keep for Stage 2

These directions were kept:

```text
Original SOFTS
Decomposition-SOFTS
Gated-STAR
Decomposition + Gated-STAR
```

## 4. Recommended Stage 2 Focus

The recommended next step was:

```text
strengthen the temporal front-end while preserving the simple SOFTS variate/core back-end
```

The main route became:

```text
Decomposition + Gated-STAR
```

Rationale:

- decomposition handles trend/seasonal/residual structure before the inverted embedding;
- gating improves selective STAR write-back;
- the two modifications act on different parts of the model and are relatively compatible.

## 5. Specific Follow-Up Ideas

The Stage 2 search focused on:

| Direction | Purpose |
| --- | --- |
| `decomposition + gated STAR` | Combine the strongest temporal-side clue with a safe STAR-side enhancement |
| `linear trend branch` | Let the trend component use a simpler and more direct forecaster |
| `branch fusion gate` | Learn how to combine trend and seasonal forecasts |
| `moving-average kernel search` | Tune how smooth the trend component should be |
| `frequency-aware embedding` | Preserve frequency information without exploding token count |
| `light temporal encoder` | Add a small temporal front-end while preserving SOFTS's variate-token design |

## 6. Later Outcome

The later experiments followed this direction and eventually selected:

```text
decomp_linear_gated_k97
```

This final decision was based on the focused full subset, where the selected candidate achieved a positive average relative MSE improvement and a stronger win-rate than the alternatives.

Final result files:

```text
suite_results/focused_full_subset/conclusion.md
suite_results/final_report/report.md
```

