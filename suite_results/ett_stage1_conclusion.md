# SOFTS ETT Stage 1 结论与后续建议

## 1. 实验范围与完成情况

- 实验范围：`ETTh1 / ETTh2 / ETTm1 / ETTm2`，`pred_len in {96, 336}`，`seed in {2021, 2022, 2023}`
- 评估对象：原始 `SOFTS` + 8 个候选改进方案
- 总任务数：`216`
- 完成情况：`216 / 216`
- 失败任务：`0`

本轮 Stage 1 的目标是做快速筛选，而不是直接确定最终论文模型。判断标准来自 `softs_30_schemes_experiment_plan.md`：

- 平均 `ΔMSE > 0`
- `win-rate >= 60%`

## 2. 最终排行榜

| 排名 | 方案 | Avg MSE | Avg MAE | Avg Rel MSE vs Original | Win-rate | Speed Ratio | Score |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Gated-STAR | 0.352498 | 0.378981 | -0.0823% | 45.83% | 1.580 | 0.8071 |
| 2 | Decomposition-SOFTS | 0.351041 | 0.377511 | +0.4098% | 41.67% | 1.009 | 0.7547 |
| 3 | Block AttnRes-SOFTS | 0.353262 | 0.379022 | -0.1693% | 37.50% | 1.334 | 0.7527 |
| 4 | Gated-STAR + Consistent-Pooling | 0.356633 | 0.380927 | -1.2594% | 20.83% | 1.842 | 0.7148 |
| 5 | Original SOFTS | 0.352014 | 0.378325 | 0.0000% | 50.00% | 1.000 | 0.7037 |
| 6 | Multi-Core Routed STAR | 0.359354 | 0.382437 | -1.9322% | 20.83% | 1.582 | 0.6492 |
| 7 | Consistent-Pooling STAR | 0.362877 | 0.384585 | -2.9423% | 12.50% | 1.819 | 0.6040 |
| 8 | Hierarchical STAR | 0.367441 | 0.386758 | -3.8246% | 25.00% | 1.333 | 0.5304 |
| 9 | Multi-Scale Patch-SOFTS | 0.385875 | 0.402195 | -10.1605% | 8.33% | 1.251 | 0.1496 |

说明：

- `Score` 是计划中定义的综合分，兼顾精度、win-rate、稳定性和效率
- `Speed Ratio > 1` 代表相对原始 SOFTS 更快
- 排名第一不等于纯精度第一

## 3. 结果解读

### 3.1 谁在纯精度上最好

如果只看平均精度，`Decomposition-SOFTS` 是本轮唯一一个平均上超过原始 SOFTS 的方案：

- Original SOFTS：`Avg MSE = 0.352014`
- Decomposition-SOFTS：`Avg MSE = 0.351041`
- 平均相对提升：`+0.4098%`

这个提升不大，但方向是正的，而且 `Avg MAE` 也同步更好。

### 3.2 谁在综合评分上最好

`Gated-STAR` 的综合分最高，原因不是它精度最强，而是：

- 精度几乎与原始版持平
- 效率明显更好
- 稳定性也较好

但它的平均 `ΔMSE` 仍然是负的，说明它更像“稳健改良”，不是明确的精度突破。

### 3.3 哪些方案没有跑出正收益

以下方案在本轮 Stage 1 中没有体现出继续主推的必要性：

- `Consistent-Pooling STAR`
- `Gated-STAR + Consistent-Pooling`
- `Multi-Core Routed STAR`
- `Hierarchical STAR`
- `Multi-Scale Patch-SOFTS`

其中 `Multi-Scale Patch-SOFTS` 退化最明显，现阶段应直接停止继续投入。

## 4. 按计划标准的筛选结论

如果严格按照 Stage 1 预设规则：

- 平均 `ΔMSE > 0`
- `win-rate >= 60%`

那么本轮没有任何一个新方案同时满足这两个条件。

具体看：

- `Decomposition-SOFTS`：平均 `ΔMSE` 为正，但 `win-rate = 41.67%`
- `Gated-STAR`：`win-rate = 45.83%`，但平均 `ΔMSE` 为负
- `Block AttnRes-SOFTS`：两项都没有过线

因此，严格意义上说，Stage 1 没有出现“无争议晋级”的方案。

## 5. 务实筛选建议

如果目标是继续推进而不是直接终止，这一轮最合理的保留对象是：

### 第一梯队：建议继续

- `Decomposition-SOFTS`
  - 唯一平均精度优于原始 SOFTS
  - 工程复杂度可控
  - 适合优先进入 Stage 2

- `Gated-STAR`
  - 综合表现最稳
  - 改动小、风险低
  - 适合做后续组合实验的“基础增强模块”

- `Block AttnRes-SOFTS`
  - 精度接近原始版
  - 结构创新性强
  - 更适合作为“论文线候选”，而不是当前最强精度线

### 第二梯队：不建议单独继续主推

- `Gated-STAR + Consistent-Pooling`
- `Multi-Core Routed STAR`

这两者都没有转化为稳定收益，但如果后续要做少量补充组合，仍可作为次级参考。

### 淘汰

- `Consistent-Pooling STAR`
- `Hierarchical STAR`
- `Multi-Scale Patch-SOFTS`

## 6. 后续计划建议

### 路线 A：以“拿结果”为主

如果你的目标是尽快得到比原始 SOFTS 更好的结果，建议：

1. 进入 Stage 2 时只保留：
   - `Original SOFTS`
   - `Decomposition-SOFTS`
   - `Gated-STAR`
   - `Block AttnRes-SOFTS`
2. 长 lookback 压测优先比较：
   - `seq_len in {96, 336, 512}`
   - `pred_len in {336, 720}`
3. 如果只允许保留 2 个新方案，优先：
   - `Decomposition-SOFTS`
   - `Gated-STAR`

### 路线 B：以“做论文故事”为主

如果你的目标是为后续论文构造更清晰的结构线，建议：

1. 保留两条主线：
   - 精度线：`Decomposition-SOFTS`
   - 结构线：`Gated-STAR` 或 `Block AttnRes-SOFTS`
2. 后续优先探索的组合，不是本轮结果，只是下一步候选：
   - `Gated-STAR + Decomposition`
   - `Gated-STAR + Block AttnRes`
   - `Decomposition + Block AttnRes`
3. 不建议再投入时间到：
   - `Patch`
   - `Consistent-Pooling`
   - `Hierarchical`

## 7. 最终建议

如果现在就要决定后续路线，我建议：

### 最保守、最务实的方案

- 把 `Decomposition-SOFTS` 作为主推进对象
- 把 `Gated-STAR` 作为辅助增强候选
- `Original SOFTS` 继续作为强基线保留

### 如果只能选一个最值得继续的单方案

- 选 `Decomposition-SOFTS`

理由：

- 它是唯一平均精度真正超过原始 SOFTS 的方案
- 提升虽小，但方向明确
- 更适合直接进入下一阶段验证是否能在更长 lookback 或更多数据集上放大收益

### 如果要选一个最值得做组合的基础模块

- 选 `Gated-STAR`

理由：

- 改动轻
- 稳定
- 很适合作为后续组合实验的“低风险增强件”

## 8. 推荐执行顺序

1. 用 `Original / Decomposition / Gated / BlockAttnRes` 跑 Stage 2 长 lookback
2. 若 `Decomposition` 在长 lookback 仍保持优势，优先升格为主模型
3. 若 `Gated` 在长 lookback 或跨数据集上更稳，则把它作为组合模块继续扩展
4. 只在前两步有明确信号时，再考虑做组合实验

