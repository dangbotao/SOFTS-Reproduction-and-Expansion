# SOFTS Decomposition Search Final Conclusion

## Search scope

The follow-up search focused on the strongest signal from previous experiments: temporal decomposition before STAR. I avoided patch, multi-core, hierarchical, and consistent-pooling directions because earlier ETT screening showed weak or negative returns.

New implemented variants:

- Linear trend branch: seasonal/residual branch uses SOFTS, trend branch uses a lightweight linear projection.
- Channel-linear trend branch: channel-specific trend linear projection.
- Larger decomposition kernels: `moving_avg` in `{49,97}`.
- Seasonal-gated and static seasonal-gated branch fusion.
- Multi-kernel decomposition over `{25,49,97}`.
- Residual-blend forecast fusion: original SOFTS forecast plus a gated correction toward the decomposition forecast.

## Best single-setting signal

For `ETTh2, seq_len=336, pred_len=720`, `Decomposition + Linear Trend + Gated-STAR` remains the strongest signal:

- 3 seeds
- Avg MSE: `0.379908` vs original `0.417823`
- Avg relative MSE improvement: `+9.0716%`
- Win-rate: `100%`

This supports the hypothesis that long-horizon ETTh2 benefits strongly from separating smooth trend modeling from STAR-based residual/channel interaction.

## Best average smoke improvement

Across the 4 smoke configs and 3 seeds:

| Scheme | Avg Rel MSE | Win-rate | Notes |
| --- | ---: | ---: | --- |
| Decomposition + Linear Trend + Gated-STAR | +0.8764% | 33.33% | Highest average, but unstable |
| Decomp Linear Gated k49 | +0.7968% | 50.00% | Better stability, lower peak gain |
| Decomp Linear Gated k97 | +0.7210% | 50.00% | Helps ETTm1 more, weaker ETTh2 long gain |
| Decomp Linear Trend k97 | +0.5928% | 58.33% | Near threshold, no STAR gate |
| Decomp Residual-Blend Linear Gated | +0.2270% | 66.67% | Best comprehensive/pass-threshold option |

## Best comprehensive scheme

The best comprehensive scheme is:

```text
Decomp Residual-Blend Linear Gated
```

Configuration:

```text
--decomposition_mode moving_avg
--moving_avg 25
--trend_branch_mode linear
--gate_mode vector
--branch_fusion gated
--forecast_fusion_mode static_residual
--forecast_fusion_init -1.0
```

Why this is the best comprehensive choice:

- It is the only searched variant that passes the current screening rule:
  - Avg relative MSE improvement > 0
  - Win-rate >= 60%
- 12-run multi-seed smoke:
  - Avg relative MSE improvement: `+0.2270%`
  - Win-rate: `66.67%`
  - Avg MSE: `0.417069` vs original `0.417859`
- It converts three subgroups positive:
  - `ETTh2, 96, 336`: `+0.2940%`, wins `2/3`
  - `ETTh2, 336, 720`: `+3.4275%`, wins `3/3`
  - `ETTm1, 96, 336`: `+1.0899%`, wins `3/3`

Main weakness:

- `ETTm1, 336, 720`: `-3.9035%`, wins `0/3`

## Interpretation

There are two viable directions depending on the goal:

1. If the goal is peak improvement on long-horizon ETTh2:
   - Use `Decomposition + Linear Trend + Gated-STAR`.
   - It gives the largest gain but is not robust across all smoke configs.

2. If the goal is comprehensive screening performance:
   - Use `Decomp Residual-Blend Linear Gated`.
   - It sacrifices peak gain but raises win-rate and passes the current acceptance rule.

## Next recommended full experiment

Run a focused Stage 2 full subset rather than another architecture search:

- datasets: `ETTh1`, `ETTh2`, `ETTm1`, `ETTm2`
- seq_len: `336`, `512`
- pred_len: `720`
- seeds: `2021`, `2022`, `2023`
- schemes:
  - `original`
  - `decomp_linear_gated`
  - `decomp_linear_gated_k97`
  - `decomp_residual_linear_gated`

Decision rule:

- If `decomp_residual_linear_gated` remains positive with win-rate >= 60%, promote it as the main robust model.
- If only `decomp_linear_gated` wins strongly on ETTh/long-horizon, use it as a targeted long-horizon variant instead of claiming global superiority.

