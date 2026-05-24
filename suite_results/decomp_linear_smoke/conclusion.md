# Decomposition Linear Trend Smoke Conclusion

## Existing experiment map

- Table3 reproduction: compares STAR pooling variants on ETT/Weather/ECL/Traffic/Solar/PEMS-style benchmarks.
- ETT Stage 1: 216 runs over ETTh1/ETTh2/ETTm1/ETTm2, pred_len in {96, 336}, seeds in {2021, 2022, 2023}; compares original SOFTS plus 8 structural variants.
- ETT Stage 2 smoke: 24 quick runs over ETTh2/ETTm1 and two long-lookback pairs; compares original, decomposition, gated, decomp-gated, decomp-frequency, and light-temporal variants.
- ETT Stage 2 full: planned for 432 runs, but the current full summary is not complete.

## Previous signal

- Stage 1: Decomposition-SOFTS was the only variant with positive average MSE improvement versus original, about +0.41%, but win-rate was only 41.67%.
- Stage 1: Gated-STAR was stable and efficient, but average MSE was slightly worse than original.
- Stage 1: Consistent pooling, hierarchical STAR, multi-core routing, and multi-scale patch did not look worth prioritizing on short ETT screening.
- Stage 2 smoke: Decomposition + Gated-STAR improved average MSE by +0.6619%, but win-rate was only 50%.
- Stage 2 smoke: Frequency-aware embedding and light temporal encoder both regressed in the existing quick settings.

## New hypothesis

The useful signal appears to come from temporal disentanglement before STAR, not from making STAR itself more complex. Trend is smooth and should not need a full STAR encoder. I added a linear trend branch:

- seasonal/residual branch: existing SOFTS encoder
- trend branch: per-channel linear projection from seq_len to pred_len
- optional Gated-STAR and gated branch fusion

## New implementation

- Added `--trend_branch_mode {star,linear}` in `SOFTS-main/run.py`.
- Added linear trend path in `SOFTS-main/models/SOFTS.py`.
- Added Stage 2 schemes in `SOFTS-main/tools/run_ett_stage2.py`:
  - `decomp_linear_trend`
  - `decomp_linear_gated`

## New smoke results

Output root: `suite_results/decomp_linear_smoke`

| Scheme | Runs | Avg MSE | Avg Rel MSE vs Original | Win-rate |
| --- | ---: | ---: | ---: | ---: |
| Decomposition + Linear Trend | 4/4 | 0.412077 | +1.5122% | 25.00% |
| Decomposition + Linear Trend + Gated-STAR | 4/4 | 0.412856 | +1.3379% | 50.00% |
| Original SOFTS | 4/4 | 0.418409 | 0.0000% | 0.00% |

The average gain is real but concentrated. The strongest case is `ETTh2, seq_len=336, pred_len=720`.

## ETTh2 long-horizon multi-seed check

Output root: `suite_results/decomp_linear_etth2_multiseed`

| Scheme | Seeds | Avg MSE | Avg Rel MSE vs Original | Win-rate |
| --- | ---: | ---: | ---: | ---: |
| Decomposition + Linear Trend + Gated-STAR | 3 | 0.379908 | +9.0716% | 100.00% |
| Decomposition + Linear Trend | 3 | 0.391368 | +6.3209% | 100.00% |
| Original SOFTS | 3 | 0.417823 | 0.0000% | 0.00% |

Per-seed MSE improvement for the gated variant:

- seed 2021: +9.4932%
- seed 2022: +6.9671%
- seed 2023: +10.7546%

## Interpretation

The new result matches the revised hypothesis on long-horizon ETTh2: simplify the trend path and keep STAR focused on seasonal/residual channel interaction. It does not yet match a stronger global claim, because ETTm1 and shorter ETTh2 settings still show regressions.

The next high-value experiment is not another broad architecture search. It should be a focused full run on long-horizon settings:

- datasets: ETTh1, ETTh2, ETTm1, ETTm2
- seq_len: 336 and 512
- pred_len: 720
- schemes: original, decomposition, decomp-gated, decomp-linear-gated
- seeds: 2021, 2022, 2023

