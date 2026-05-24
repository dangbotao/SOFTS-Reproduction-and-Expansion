# SOFTS Improvement Scheme Plan

This document records the design rationale for the SOFTS improvement experiments. It is a planning note, not a final result report. Final results should be read from `suite_results/final_report/report.md` and the summaries under `suite_results/`.

## 1. Goal

After reproducing the original SOFTS results, this project explored whether the SOFTS architecture could be improved on ETT-style long-term forecasting tasks.

The goal of this plan was to define a broad but controlled set of candidate modifications, run an efficient first-stage screening, and identify directions worth deeper experiments.

The focus was not to stack many large modules, but to test changes that match SOFTS's own structure:

- stronger selective information aggregation;
- better cross-channel interaction;
- better preservation of temporal patterns before the inverted embedding;
- improved depth aggregation;
- lightweight latent, sparse, or memory-style extensions.

## 2. SOFTS Baseline Understanding

SOFTS is built around an inverted representation of multivariate time series.

Instead of treating each timestamp as a token, it treats each variable/channel as a token:

```text
input:  [B, L, C]
token:  [B, C, d_model]
```

The core mechanism can be summarized as:

1. **Inverted embedding**  
   Each channel's full lookback window is projected into one compact token.

2. **STAR interaction**  
   The STAR module aggregates channel information into a shared core and redistributes it back to each channel.

3. **Forecast projection**  
   The updated channel tokens are mapped to the prediction horizon.

SOFTS is efficient because it avoids expensive attention over long temporal sequences and focuses on cross-variable interaction.

## 3. Assumed Bottlenecks

The candidate schemes were designed around four possible bottlenecks.

### 3.1 Temporal Compression

Each channel's full lookback window is compressed into one token. This may lose:

- local phase information;
- short-term change patterns;
- multi-scale periodicity;
- patch-level temporal dynamics.

### 3.2 Single Global Core Capacity

A single shared core may be insufficient for:

- heterogeneous channel groups;
- multiple latent regimes;
- regime-dependent dependencies.

### 3.3 Pooling and Write-Back

The STAR core aggregation and redistribution path may benefit from more selective pooling, gating, or sparse routing.

### 3.4 Depth Aggregation

Stacked SOFTS layers use ordinary residual aggregation. Deeper variants may need explicit cross-layer selection.

## 4. Candidate Families

The original brainstorming list contained 30 candidate schemes. They can be grouped into the following families.

| Family | Representative schemes | Purpose |
| --- | --- | --- |
| Selective write-back | Gated-STAR, group-wise gate, adaptive norm gate | Control how much global information is written back to each channel |
| Multi-core / sparse interaction | Multi-Core Routed STAR, Sparse-STAR, Latent-STAR | Replace one global core with multiple or sparse latent cores |
| Temporal front-end | Decomposition-SOFTS, Multi-Scale Patch, Frequency-aware embedding, Light temporal encoder | Preserve more temporal structure before STAR |
| Depth aggregation | Block AttnRes, Cross-Layer Core Memory | Improve how information is combined across layers |
| Memory / motif extensions | Memory Slots, Motif Dictionary, Test-Time Adaptive Core | Add persistent or retrieval-like temporal pattern memory |
| Forecast head variants | Horizon-aware router, causal conv refinement, uncertainty-gated fusion | Make the output head more horizon-aware or adaptive |

## 5. First-Stage Priority Schemes

For the first ETT screening stage, the project selected a smaller set of practical candidates:

| Scheme | Main idea |
| --- | --- |
| `Original SOFTS` | Baseline |
| `Gated-STAR` | Add a gate to the STAR output write-back path |
| `Consistent-Pooling STAR` | Replace stochastic train-time pooling with expectation-style pooling |
| `Gated-STAR + Consistent-Pooling` | Combine write-back gating with expectation pooling |
| `Multi-Core Routed STAR` | Replace the single core with multiple routed cores |
| `Multi-Scale Patch-SOFTS` | Use multi-scale patch summaries before STAR |
| `Decomposition-SOFTS` | Decompose the input into trend and seasonal/residual components |
| `Hierarchical STAR` | Build local cores before a global core |
| `Block AttnRes-SOFTS` | Use cross-layer attention-style aggregation |

These schemes were implemented as command-line variants in `SOFTS-main/run.py` and `SOFTS-main/models/SOFTS.py`.

## 6. Stage 1 Screening Design

The first-stage screening used ETT datasets because they are standard long-term forecasting benchmarks and are relatively efficient to run.

Planned screening scope:

```text
datasets: ETTh1 / ETTh2 / ETTm1 / ETTm2
pred_len: 96 / 336
seeds: 2021 / 2022 / 2023
```

The decision criteria were:

```text
average relative MSE improvement > 0
win-rate >= 60%
```

The goal was not to choose the final model immediately, but to decide which directions should continue to Stage 2.

## 7. How This Plan Connects to Later Results

This plan explains why Stage 1 tested the selected candidate schemes.

The actual Stage 1 results are in:

```text
suite_results/ett_stage1/summary.md
suite_results/ett_stage1_conclusion.md
```

The later decomposition-focused search is in:

```text
suite_results/ett_stage2/
suite_results/decomp_*/
suite_results/decomp_search_final_conclusion.md
```

The final accepted candidate is explained in:

```text
suite_results/focused_full_subset/conclusion.md
suite_results/final_report/report.md
```

