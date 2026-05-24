# Focused Full Subset Conclusion

## Run scope

Command scope:

```text
ETTh1 / ETTh2 / ETTm1 / ETTm2
seq_len in {336, 512}
pred_len = 720
seeds = {2021, 2022, 2023}
schemes = original / decomp_linear_gated / decomp_linear_gated_k97 / decomp_residual_linear_gated
```

Output root: `suite_results/focused_full_subset`

Status:

- Completed: `96/96`
- Failed: `0`
- Missing: `0`

## Overall ranking

| Rank | Scheme | Avg MSE | Avg MAE | Avg Rel MSE vs Original | Win-rate | Accepted |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 1 | Decomposition + Linear Trend + Gated-STAR | 0.431259 | 0.441201 | +2.6520% | 54.17% | no |
| 2 | Decomp Linear Gated k97 | 0.430719 | 0.441174 | +2.5863% | 66.67% | yes |
| 3 | Original SOFTS | 0.442698 | 0.449864 | 0.0000% | 0.00% | no |
| 4 | Decomp Residual-Blend Linear Gated | 0.452793 | 0.453505 | -2.0657% | 54.17% | no |

## Decision

The best focused-full scheme is:

```text
decomp_linear_gated_k97
```

It is the only candidate that passes the screening rule:

- Avg relative MSE improvement > 0
- Win-rate >= 60%

It is slightly below `decomp_linear_gated` in average relative MSE, but it is much more stable:

- `decomp_linear_gated`: `+2.6520%`, win-rate `54.17%`
- `decomp_linear_gated_k97`: `+2.5863%`, win-rate `66.67%`

## Dataset-level results

| Scheme | Dataset | Avg Rel MSE | Wins |
| --- | --- | ---: | ---: |
| decomp_linear_gated | ETTh1 | -4.3575% | 0/6 |
| decomp_linear_gated | ETTh2 | +11.5802% | 6/6 |
| decomp_linear_gated | ETTm1 | +2.3250% | 3/6 |
| decomp_linear_gated | ETTm2 | +1.0604% | 4/6 |
| decomp_linear_gated_k97 | ETTh1 | -0.1209% | 2/6 |
| decomp_linear_gated_k97 | ETTh2 | +8.4256% | 6/6 |
| decomp_linear_gated_k97 | ETTm1 | +4.0723% | 5/6 |
| decomp_linear_gated_k97 | ETTm2 | -2.0319% | 3/6 |
| decomp_residual_linear_gated | ETTh1 | -9.1851% | 0/6 |
| decomp_residual_linear_gated | ETTh2 | +3.2451% | 6/6 |
| decomp_residual_linear_gated | ETTm1 | -2.4981% | 2/6 |
| decomp_residual_linear_gated | ETTm2 | +0.1753% | 5/6 |

## Seq-len-level results

| Scheme | Seq Len | Avg Rel MSE | Wins |
| --- | ---: | ---: | ---: |
| decomp_linear_gated | 336 | +2.1653% | 6/12 |
| decomp_linear_gated | 512 | +3.1388% | 7/12 |
| decomp_linear_gated_k97 | 336 | +2.5920% | 9/12 |
| decomp_linear_gated_k97 | 512 | +2.5805% | 7/12 |
| decomp_residual_linear_gated | 336 | -3.4739% | 5/12 |
| decomp_residual_linear_gated | 512 | -0.6575% | 8/12 |

## Interpretation

`decomp_linear_gated_k97` is the best comprehensive full-subset model. The larger moving-average kernel reduces the ETTh1 and ETTm1 instability seen in `decomp_linear_gated`, while preserving a strong ETTh2 long-horizon gain.

The residual-blend idea did not transfer from smoke to full. It improved some win counts, but the extra original branch hurt average performance, especially on ETTh1 and ETTm1.

The main remaining weakness is ETTm2 at `seq_len=512`, where `decomp_linear_gated_k97` averages `-6.3489%`. This suggests the k97 smoothing is too aggressive for that dataset/window, even though it improves stability elsewhere.

## Recommendation

Promote `decomp_linear_gated_k97` as the current main candidate for the long-horizon ETT line.

Use `decomp_linear_gated` as a targeted ETTh2 variant, not as the main comprehensive model, because it wins ETTh2 strongly but loses all ETTh1 settings in this focused full subset.

