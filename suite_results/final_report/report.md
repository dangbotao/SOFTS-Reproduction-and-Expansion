# SOFTS 复现、改进探索与最终方案报告

生成时间：2026-05-07  
工作目录：`SOFTS-main`  
结果目录：`suite_results/final_report`  
原始实验目录：`suite_results/*`

## 结论先行

当前最值得保留的改进方案是 `decomp_linear_gated_k97`，即 **移动平均分解 + 线性趋势分支 + 季节分支 Gated-STAR + 趋势/季节动态门控融合，移动平均核为 97**。

在最终 focused full subset 上，它超过了 original baseline：平均 MSE 从 `0.442698` 降到 `0.430719`，平均相对 MSE 提升 `+2.5863%`，24 个配对设置里赢了 `16/24`，win-rate `66.67%`。这是本轮所有候选里唯一同时满足“平均提升为正”和“win-rate >= 60%”的方案。

`decomp_linear_gated` 的平均相对提升略高，为 `+2.6520%`，但 win-rate 只有 `54.17%`，并且 ETTh1 全输；所以它更像 ETTh2 长预测的专用变体，不适合作为综合默认方案。`decomp_residual_linear_gated` 在小规模 smoke 里看起来能提高胜率，但 focused full 后平均 MSE 退化 `-2.0657%`，应当丢弃或降级为后续研究分支。

![Focused full gain and win-rate](figures/focused_full_gain_winrate.png)

## 实验总览

这次整理覆盖了 baseline 复现、论文消融复现、第一阶段大范围候选筛选、第二阶段 decomposition 系列搜索，以及最终 focused full subset。按汇总文件统计，共有 `729` 个 completed specs；这个数字包含不同阶段中重复跑过的 baseline 或候选，用于说明实验工作量，不应理解为互不重复的配置数。

| Experiment | Completed | Failed/Missing | Key result | Path |
| --- | --- | --- | --- | --- |
| Main reproduction | 48 | 0/0 | close datasets 12/12 | `main/summary.json` |
| Table 3 ablation | 120 | 0/0 | ablation rows 30; completed 120/120 | `table3/summary.json` |
| ETT Stage 1 screening | 216 | 0/0 | Decomposition-SOFTS: +0.4098%, win 41.67% | `ett_stage1/summary.json` |
| Stage 2 initial smoke | 24 | 0/0 | Decomposition + Gated-STAR: +0.6619%, win 50.00% | `ett_stage2/smoke_summary.json` |
| Linear decomposition smoke | 12 | 0/0 | Decomposition + Linear Trend: +1.5122%, win 25.00% | `decomp_linear_smoke/smoke_summary.json` |
| ETTh2 multiseed check | 9 | 0/0 | Decomposition + Linear Trend + Gated-STAR: +9.0716%, win 100.00% | `decomp_linear_etth2_multiseed/smoke_summary.json` |
| Decomposition search v2 | 32 | 0/0 | Decomp Linear Gated k49: +0.8237%, win 75.00% | `decomp_search_v2/smoke_summary.json` |
| Decomposition search v2 multiseed | 48 | 0/0 | Decomposition + Linear Trend + Gated-STAR: +0.8764%, win 33.33% | `decomp_search_v2_multiseed/smoke_summary.json` |
| Kernel k97 search | 24 | 0/0 | Decomp Linear Gated k97: +1.1718%, win 75.00% | `decomp_kernel_search/smoke_summary.json` |
| Kernel k97 multiseed | 36 | 0/0 | Decomp Linear Gated k97: +0.7210%, win 50.00% | `decomp_kernel_k97_multiseed/smoke_summary.json` |
| Multi-kernel search | 20 | 0/0 | Decomp Linear Gated k97: +1.1718%, win 75.00% | `decomp_multikernel_search/smoke_summary.json` |
| Residual-blend search | 20 | 0/0 | Decomp Linear Gated k97: +1.1718%, win 75.00% | `decomp_residual_search/smoke_summary.json` |
| Residual-blend multiseed | 24 | 0/0 | Decomp Residual-Blend Linear Gated: +0.2270%, win 66.67% | `decomp_residual_k25_multiseed/smoke_summary.json` |
| Focused full subset | 96 | 0/0 | Decomp Linear Gated k97: +2.5863%, win 66.67% | `focused_full_subset/summary.json` |

主要附件：

- 完整实验清单：[`tables/experiment_inventory.csv`](tables/experiment_inventory.csv)
- 候选方案演化表：[`tables/candidate_timeline.csv`](tables/candidate_timeline.csv)
- focused full 原始结果：[`../focused_full_subset/raw_results.csv`](../focused_full_subset/raw_results.csv)
- focused full 配对对比：[`../focused_full_subset/pairwise_vs_original.csv`](../focused_full_subset/pairwise_vs_original.csv)

## 代码改动范围

本轮改动集中在 SOFTS 模型本体、命令行参数和 ETT 实验编排脚本。

- `run.py` 增加了 `--decomposition_mode`、`--moving_avg_kernels`、`--trend_branch_mode`、`--branch_fusion`、`--forecast_fusion_mode`、`--forecast_fusion_init` 等开关。
- `models/SOFTS.py` 增加了 `MultiKernelSeriesDecomposition`、`ChannelLinear`、线性/通道线性趋势分支、趋势/季节融合门、forecast residual fusion，以及诊断信息输出。
- `tools/run_ett_stage2.py` 增加了 decomposition 搜索用的 scheme，包括 `decomp_linear_gated`、`decomp_linear_gated_k97`、`decomp_residual_linear_gated`、multi-kernel、seasonal-gated 和 channel-linear 等变体。

核心思想是把输入先拆成趋势项和季节/残差项：趋势项交给更直接的线性预测器，季节项保留 SOFTS 的 STAR 交互能力，再用可学习 gate 动态融合两个预测分支。k97 版本只改变 moving-average kernel，更大窗口会让趋势项更平滑，从 focused full 结果看它牺牲了一部分 ETTh2 峰值收益，但换来了更稳定的整体胜率。

## Baseline 复现

主复现使用 original SOFTS stochastic 设置，覆盖 12 个数据集组和 4 个 horizon，共 48/48 完成，失败 0，缺失 0。所有数据集平均结果都落在预设 close reproduction 规则内，没有异常 horizon。

![Main reproduction MSE](figures/main_reproduction_mse.png)

| Dataset | Paper MSE/MAE | Actual MSE/MAE | abs diff MSE | Close |
| --- | --- | --- | --- | --- |
| ETTm1 | 0.393/0.402 | 0.400/0.407 | 0.007244 | yes |
| ETTm2 | 0.287/0.330 | 0.292/0.332 | 0.004785 | yes |
| ETTh1 | 0.449/0.443 | 0.449/0.443 | 0.000015 | yes |
| ETTh2 | 0.373/0.400 | 0.379/0.404 | 0.006231 | yes |
| ECL | 0.174/0.264 | 0.175/0.265 | 0.000888 | yes |
| Traffic | 0.409/0.267 | 0.409/0.267 | 0.000265 | yes |
| Weather | 0.255/0.278 | 0.257/0.279 | 0.002248 | yes |
| Solar | 0.229/0.256 | 0.232/0.258 | 0.002579 | yes |
| PEMS03 | 0.104/0.210 | 0.106/0.213 | 0.002194 | yes |
| PEMS04 | 0.102/0.208 | 0.103/0.208 | 0.000800 | yes |
| PEMS07 | 0.086/0.184 | 0.088/0.186 | 0.002280 | yes |
| PEMS08 | 0.138/0.220 | 0.144/0.226 | 0.005519 | yes |

最大平均 MSE 漂移出现在 ETTm1、ETTh2、PEMS08，但绝对量仍然较小。ETTh1、Traffic、PEMS04 与论文均值非常接近。这个阶段的意义是确认后续改进比较的 baseline 不是坏复现，否则后续所有提升都没有可信度。

![Main reproduction absolute diff](figures/main_reproduction_abs_diff.png)

## Table 3 消融复现

Table 3 复现覆盖 6 个数据集、4 个 horizon、5 种 STAR/pooling 模式，共 120/120 完成。整体结论与论文主张一致：去掉 STAR 通常会弱，Stochastic 是稳健的强模式；但 Weighted 在 Traffic、Solar、Weather 上比论文表中的数值明显更强，说明 pooling 变体之间的排序存在实现和随机性敏感性。

![Table 3 actual heatmap](figures/table3_actual_mse_heatmap.png)

| Dataset | Paper best | Actual best | Match |
| --- | --- | --- | --- |
| ECL | Stochastic (0.174/0.264) | Stochastic (0.175/0.265) | yes |
| ETTh2 | Stochastic (0.373/0.400) | Stochastic (0.379/0.404) | yes |
| PEMS04 | Stochastic (0.102/0.208) | Stochastic (0.103/0.208) | yes |
| Solar | Stochastic (0.229/0.256) | Mean (0.228/0.257) | no |
| Traffic | Max (0.406/0.271) | Stochastic (0.409/0.267) | no |
| Weather | Stochastic (0.255/0.278) | Weighted (0.256/0.278) | no |

论文最优和复现最优完全一致的数据集是 ETTh2、ECL、PEMS04。Traffic 复现中 Stochastic 略优，Weather 中 Weighted 略优，Solar 中 Mean 略优。这里没有直接推动最终方案选择，但它提供了两个重要信号：第一，STAR 确实有价值；第二，在 STAR 分支上继续做复杂 pooling 改动，收益未必稳定。

![Table 3 drift heatmap](figures/table3_mse_diff_heatmap.png)

## Stage 1：大范围候选筛选

Stage 1 在 ETTh1/ETTh2/ETTm1/ETTm2 上用 pred_len 96/336 和 3 个 seed 做粗筛。目标不是直接定最终方案，而是先排除明显不值得继续投入的方向。

| Rank | Scheme | Avg MSE | Rel MSE | Win-rate | Score |
| --- | --- | --- | --- | --- | --- |
| 1 | Decomposition-SOFTS | 0.351041 | +0.4098% | 41.67% | 0.7547 |
| 2 | Original SOFTS | 0.352014 | +0.0000% | 50.00% | 0.7037 |
| 3 | Gated-STAR | 0.352498 | -0.0823% | 45.83% | 0.8071 |
| 4 | Block AttnRes-SOFTS | 0.353262 | -0.1693% | 37.50% | 0.7527 |
| 5 | Gated-STAR + Consistent-Pooling | 0.356633 | -1.2594% | 20.83% | 0.7148 |
| 6 | Multi-Core Routed STAR | 0.359354 | -1.9322% | 20.83% | 0.6492 |
| 7 | Consistent-Pooling STAR | 0.362877 | -2.9423% | 12.50% | 0.6040 |
| 8 | Hierarchical STAR | 0.367441 | -3.8246% | 25.00% | 0.5304 |
| 9 | Multi-Scale Patch-SOFTS | 0.385875 | -10.1605% | 8.33% | 0.1496 |

![Stage 1 relative MSE](figures/stage1_rel_mse_improvement.png)

从 Stage 1 看，`Decomposition-SOFTS` 是唯一平均 MSE 明确为正的候选；`Gated-STAR` 的综合分最高主要来自胜率、稳定性和速度，但平均精度几乎没有提升。`Multi-Scale Patch`、`Hierarchical`、`Consistent-Pooling`、`Multi-Core Routed` 等方向平均退化明显，因此后续没有继续把主资源投到这些方向。

![Stage 1 tradeoff](figures/stage1_tradeoff_scatter.png)

## Stage 2：从组合 smoke 到 decomposition 主线

初始 Stage 2 smoke 比较了 decomposition、gated、decomp+gated、frequency-aware、light temporal 等组合。最好的组合是 `Decomposition + Gated-STAR`，平均 MSE 提升 `+0.6619%`，win-rate 50%。这说明 decomposition 和 gating 有叠加空间，但还没有达到可接受标准。

| Scheme | Avg MSE | Rel MSE | Win-rate |
| --- | --- | --- | --- |
| Decomposition + Gated-STAR | 0.415172 | +0.6619% | 50.00% |
| Original SOFTS | 0.417855 | +0.0000% | 0.00% |
| Decomposition-SOFTS | 0.419293 | -0.3449% | 25.00% |
| Gated-STAR | 0.420264 | -0.5770% | 25.00% |
| Decomposition + Frequency-aware Inverted Embedding | 0.427202 | -2.2099% | 0.00% |
| Light Temporal Encoder + STAR | 0.428834 | -2.5922% | 0.00% |

![Stage 2 initial smoke](figures/stage2_initial_smoke_rel_mse.png)

之后实验重点转向 decomposition 的结构细化，而不是继续堆 STAR 复杂度。主要尝试包括：

- `decomp_linear_trend`：趋势分支从 STAR 改成 Linear，减少趋势项被跨变量交互扰动。
- `decomp_linear_gated`：趋势 Linear，季节 Gated-STAR，趋势/季节用动态 gate 融合。
- k13/k49/k97：搜索 moving-average kernel，观察趋势平滑强度的影响。
- seasonal-gated/static-seasonal：改变 gate 是否偏向季节项或使用静态融合。
- channel-linear：让趋势分支按通道独立线性建模。
- multi-kernel：多个 kernel 同时分解再融合。
- residual-blend：在 decomposition forecast 外再混入一条 original forecast 残差分支。

实验轨迹如下。每个阶段的点都是该阶段平均相对 MSE 最好的非 original 候选。

![Experiment trajectory](figures/experiment_trajectory_best_candidate.png)

| Stage | Best candidate | Tasks | Rel MSE | Win-rate |
| --- | --- | --- | --- | --- |
| Stage2 smoke | Decomposition + Gated-STAR | 4/4 | +0.6619% | 50.00% |
| Linear smoke | Decomposition + Linear Trend | 4/4 | +1.5122% | 25.00% |
| ETTh2 multiseed | Decomposition + Linear Trend + Gated-STAR | 3/3 | +9.0716% | 100.00% |
| Search v2 single | Decomposition + Linear Trend + Gated-STAR | 4/4 | +1.3379% | 50.00% |
| Search v2 multiseed | Decomposition + Linear Trend + Gated-STAR | 12/12 | +0.8764% | 33.33% |
| Kernel single | Decomposition + Linear Trend | 4/4 | +1.5122% | 25.00% |
| Kernel k97 multiseed | Decomp Linear Gated k97 | 12/12 | +0.7210% | 50.00% |
| Multi-kernel single | Decomposition + Linear Trend + Gated-STAR | 4/4 | +1.3379% | 50.00% |
| Residual single | Decomposition + Linear Trend + Gated-STAR | 4/4 | +1.3379% | 50.00% |
| Residual multiseed | Decomp Residual-Blend Linear Gated | 12/12 | +0.2270% | 66.67% |
| Focused full | Decomposition + Linear Trend + Gated-STAR | 24/24 | +2.6520% | 54.17% |

所有候选的 gain/win-rate 分布显示：不少 smoke 结果在平均提升上看起来不错，但 win-rate 不稳定；最终 k97 不是单点收益最高的方案，而是稳定性更好的方案。

![Candidate tradeoff](figures/candidate_tradeoff_scatter.png)

## Focused Full Subset：最终决策实验

最终实验按用户指定范围运行：ETTh1/ETTh2/ETTm1/ETTm2 × seq_len {336,512} × pred_len 720 × seeds {2021,2022,2023}，比较 `original`、`decomp_linear_gated`、`decomp_linear_gated_k97`、`decomp_residual_linear_gated`，共 96/96 完成，失败 0，缺失 0。

运行命令记录在 `suite_results/focused_full_subset/launcher_meta.txt`，实际使用 CUDA 环境 `D:\deep learning\envs\5020\python.exe`。

| Rank | Scheme | Avg MSE | Avg MAE | Rel MSE | Win-rate | Seed std | Accepted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Decomp Linear Gated k97 | 0.430719 | 0.441174 | +2.5863% | 66.67% | 0.019318 | yes |
| 2 | Decomposition + Linear Trend + Gated-STAR | 0.431259 | 0.441201 | +2.6520% | 54.17% | 0.012615 | no |
| 3 | Original SOFTS | 0.442698 | 0.449864 | +0.0000% | 0.00% | 0.000000 | no |
| 4 | Decomp Residual-Blend Linear Gated | 0.452793 | 0.453505 | -2.0657% | 54.17% | 0.009630 | no |

![Focused full overall MSE](figures/focused_full_overall_mse.png)

### 数据集维度

| Scheme | Dataset | Avg Rel MSE | Wins |
| --- | --- | --- | --- |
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

![Focused full dataset heatmap](figures/focused_full_dataset_heatmap.png)

关键观察：

- `decomp_linear_gated` 在 ETTh2 上非常强，`+11.5802%` 且 6/6 全赢，但 ETTh1 是 `-4.3575%` 且 0/6 全输。
- `decomp_linear_gated_k97` 在 ETTh2 仍然强，`+8.4256%` 且 6/6 全赢；ETTm1 提升到 `+4.0723%` 且 5/6 赢；ETTh1 从 k25 的全输改善到接近持平，`-0.1209%`，2/6 赢。
- `decomp_residual_linear_gated` 在 ETTh2 和 ETTm2 的胜数不差，但 ETTh1/ETTm1 平均退化太多，综合不能接受。

### seq_len 维度

| Scheme | Seq Len | Avg Rel MSE | Wins |
| --- | --- | --- | --- |
| decomp_linear_gated | 336 | +2.1653% | 6/12 |
| decomp_linear_gated | 512 | +3.1388% | 7/12 |
| decomp_linear_gated_k97 | 336 | +2.5920% | 9/12 |
| decomp_linear_gated_k97 | 512 | +2.5805% | 7/12 |
| decomp_residual_linear_gated | 336 | -3.4739% | 5/12 |
| decomp_residual_linear_gated | 512 | -0.6575% | 8/12 |

![Focused full seq len](figures/focused_full_seq_len_bars.png)

k97 在 seq_len 336 和 512 上的平均提升几乎一致：`+2.5920%` vs `+2.5805%`。这也是它被选中的重要原因。相比之下，residual-blend 虽然在 seq_len 512 的 win-rate 看起来不错，但平均 MSE 仍然为负，说明它赢的是较小幅度样本，输的是较大幅度样本。

更细的 dataset × seq_len 热力图如下，其中每个格子的第二行是 win count。

![Focused full config heatmap](figures/focused_full_config_heatmap.png)

### 分布、稳定性和耗时

从 24 个配对设置的分布看，k97 的中位数和胜率更均衡；`decomp_linear_gated` 的分布更依赖 ETTh2 大幅收益抵消 ETTh1 损失。seed std 上 k97 更高，说明它并不是“随机性最小”的方案，但综合胜率和平均 MSE 最好。

![Focused full distribution](figures/focused_full_pairwise_distribution.png)

![Focused full seed std](figures/focused_full_seed_std.png)

耗时方面，focused full 的平均单 run 时长显示 original 约 `30.71s`，`decomp_linear_gated_k97` 约 `50.98s`，约为 original 的 `1.66x`。这不是严格 benchmark，但提示 k97 方案有可见成本，后续若做工程落地需要优化训练/推理开销。

![Focused full runtime](figures/focused_full_runtime.png)

branch fusion gate 的均值没有明显饱和，说明模型并不是简单固定选择趋势或季节某一边，而是在不同数据集上保留了动态融合空间。

![Focused full branch gate](figures/focused_full_branch_gate_mean.png)

## 为什么最终选择 k97

选择 `decomp_linear_gated_k97` 的理由不是单一指标最大，而是综合表现最好：

- 平均 MSE 明确超过 original：`0.430719` vs `0.442698`。
- 平均相对 MSE 提升 `+2.5863%`，不是只靠单 seed。
- win-rate `66.67%`，达到筛选规则。
- ETTh2 长预测仍保持强收益，同时明显缓解 `decomp_linear_gated` 在 ETTh1 上的灾难性不稳定。
- 相比 residual-blend，它没有引入额外 original forecast 分支，结构更干净，focused full 迁移更可靠。

更直观地说，k25 的 `decomp_linear_gated` 是“收益上限更高但偏科”，k97 是“收益略低但综合可用”。本轮目标是找综合性能提升最高的方案，因此最终选 k97。

## 没有继续采用的方向

- Gated-STAR 单独改动：Stage 1 综合分高，但平均 MSE 不提升，适合当稳定性研究对象，不适合作为主提升方案。
- Consistent pooling、multi-core routed、hierarchical、multi-scale patch：Stage 1 平均退化，暂时停止。
- Frequency-aware inverted embedding、light temporal encoder：Stage 2 smoke 退化，停止。
- Channel-linear trend：单 seed 没有超过 linear gated 主线，停止。
- Multi-kernel decomposition：单 seed 有收益，但不超过 k97/k25 主线，且复杂度更高，停止。
- Residual-blend：smoke 和多 seed 小样本曾看起来可行，但 focused full 平均退化，停止。

## 仍然有探索和优化空间

有，而且比较明确：

1. 自适应 kernel：k97 在 ETTh1/ETTm1 稳定性更好，但 ETTm2 尤其 seq_len 512 有弱点。可以尝试按 dataset/window 学习 kernel 权重，或者在 k49/k97 间做轻量选择，而不是固定单核。
2. ETTm2 专项修正：focused full 里 k97 的主要短板来自 ETTm2，可以单独搜索 kernel 49/73/97、gate init、trend dropout 或更弱平滑。
3. Gate 正则：branch gate 当前没有饱和，但不同数据集 gate 均值差异有限，可以尝试熵正则、温度、按 horizon 的 gate 或按变量组的 gate。
4. 成本优化：k97 训练耗时约为 original 的 `1.66x`。若要作为默认模型，需要检查 moving average 实现、缓存、batch 设置和是否能减少重复分支计算。
5. 跨数据集验证：最终决策实验是 ETT 长预测 focused subset。要把它作为通用 SOFTS 改进，还需要扩到 ECL、Traffic、Weather、Solar、PEMS，并加入多 horizon 结果。
6. 统计检验：当前用平均提升和 win-rate 做工程筛选；如果要写论文级结论，建议对 24 对 paired results 做 paired t-test/bootstrap confidence interval。

## 最终推荐

- 当前主推方案：`decomp_linear_gated_k97`。
- 当前 baseline 状态：original SOFTS 复现成功，仍应作为全数据集默认参考线。
- 当前特化方案：`decomp_linear_gated` 可保留为 ETTh2 pred_len 720 专项候选。
- 当前放弃方案：`decomp_residual_linear_gated`、frequency-aware、light temporal、multi-scale patch、hierarchical、multi-core routed、consistent pooling、multi-kernel 主线。

如果下一步继续追性能，最务实的路线是从 `decomp_linear_gated_k97` 出发，做自适应 kernel 或 ETTm2 seq_len 512 专项修正，然后再扩到 ECL/Traffic/Weather/Solar/PEMS 做通用性验证。

## 附录：可追溯文件

- 主复现 summary：[`../main/summary.md`](../main/summary.md)
- Table 3 summary：[`../table3/summary.md`](../table3/summary.md)
- Stage 1 summary：[`../ett_stage1/summary.md`](../ett_stage1/summary.md)
- Stage 2 smoke summary：[`../ett_stage2/smoke_summary.md`](../ett_stage2/smoke_summary.md)
- Focused full summary：[`../focused_full_subset/summary.md`](../focused_full_subset/summary.md)
- Focused full conclusion：[`../focused_full_subset/conclusion.md`](../focused_full_subset/conclusion.md)
- 本报告图表目录：[`figures`](figures)
- 本报告表格目录：[`tables`](tables)
