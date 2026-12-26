# 阶段一收尾实验方案、证据卡与 RAG/Qwen 架构设计及待核查问题

2026-12-26 · 回复 [reply-p0-20261226.md](reply-p0-20261226.md) · 对应提交 `dc403f6`

> **本轮共识与决策**：预测端换曲线已证实 `P` 对实测曲线高度敏感（七研究只读 `P` 跌 **−0.0946 AUC**、完整 `gate` 跌 **−0.0951 AUC**，7/7 研究全胜），且 794 份临床缓存质子常数一致为 `±1.0072764665789`。**正式确立以 `P`（谱内局部非成员邻居相对表征）作为当前核心底座**，立刻用低成本 CPU 实验完成阶段一训练侧验真、拆清路由预训练净收益、查明杭州 30.12% 窗口截断损失；随后进入“轻 QC 参照 + 可追溯通路证据卡 + KEGG/PubMed RAG + Qwen 循证 CoT”的工程落地。

---

## 一、阶段一收尾：三项必跑 CPU 实验（实验 A / B / C）

本地已验证单套 `35×5×3` 读头重训仅需约 20 分钟串行 CPU（多进程数分钟），无需 GPU。建议按 A → B → C 顺序执行，每组实验只改动单一变量，结果统一写入新目录并汇总到 `docs/`。

### 实验 A：训练侧曲线实测价值验真（最高优先级）
- **目的**：弥补预测端干预无法排除“训练侧拟合位置偏置”的缺口，证明 `P` 在**重新训练同容量分类头**后依然显著受益于真实曲线数值。
- **对比三组（保持验证折与留出测试谱完全不变，等预算、同内折选型）**：
  1. `real_P`：真实曲线构造的 `P`（同时修正确保 `heads_t.py::Bank` 的 full P 与 `oof_f.py` 的内折路径一致）；
  2. `train_swap_P`：仅对**训练子集**做同研究同拟合窗内循环换曲线（五项曲线量与定位一起移走并重找邻居，建议独立置换 3–4 次取平均），测试集保持真实曲线；
  3. `coverage_only_head`：同容量纯覆盖基线头，显式输入每条通路的拟合成员数、有效成员数、合格邻居数、支持度与有效掩码，**不给任何曲线数值**（避免全常数曲线导致相对差分退化为零）。
- **准出标准（事前锁定）**：
  - `real_P` 相对 `train_swap_P` 与 `coverage_only_head` 的七研究加权 AUC、ACC 差值，其 5,000 次按研究和病健分层配对重抽的 **95% 区间下界均严格 > 0**；
  - 至少 **4/7** 项研究在 5/5 名单上双胜；逐项单列天津（151）与杭州（101）。

### 实验 B：拆清“谱内局部邻居物理构造” vs “路由预训练”的净收益
- **目的**：预测端固定头测试中，纯静态路由已达 **0.6438 / 60.69%**（完整 gate **0.6506 / 62.54%**），距 `narrow` 第 30 轮仅差约 0.023 AUC。需消除固定头对第 30 轮分布的适配偏置，测出路由预训练的真实净增益。
- **对比三组（同一份曲线摘要与邻域定义，各自从头重训同容量读头）**：
  1. `static_route_retrained`（纯静态路由）；
  2. `narrow_ep0_retrained`（第 0 轮结构先验路由）；
  3. `narrow_ep30_retrained`（第 30 轮预训练路由）。
- **输出**：同时报告**仅 `P`** 与 **完整 `gate`**（并列记录“原头迁移”与“重新训练”两套数值）。
- **决策规则**：若 `narrow_ep30` 重训后相对 `static_route` 净增 < 0.01 AUC，则将方法核心明确收敛为“谱内局部邻域通路相对表征”（大幅简化系统复杂度、提高可解释性）；若净增稳定显著，再补跑完整随机 `shield/student` 骨干对照。

### 实验 C：定位杭州 `P = 0.4934` 是否由 593 窗掩码截断（保留率 30.12%）引发
- **背景**：相同 593 窗掩码下，捷克保留 100%，北京胰保留 51.86%，杭州仅保留 30.12%（15,580 / 51,728），且杭州原始质心点最低强度 1,100.64（无弱档）。
- **对比三组窗口准入策略（优先在胰腺癌方向 + 主评测 7 项同名单上跑通）**：
  1. `mask_593`（现有基线）；
  2. `all_valid_windows`（不裁剪为 593，使用全部有效拟合窗参与 `panel_i.summaries` 邻域查找与通路聚合）；
  3. `high_intensity_common`（在共同窗中过滤弱信号档，模拟杭州上游 1,100 截断，用以剥离“上游截断”与“血清→血浆跨介质”各自的影响）。
- **输出**：分别报告各队列进入 `P` 的窗口保留率、每条通路平均合格邻居数、以及只读 `P` / 完整 `gate` 的 AUC 与 ACC。

---

## 二、阶段二设计：轻 QC 参照验证 + 零接触外部盲测协议

### 1. 轻 QC / 少量无标签参照衰减曲线（`cross` / `root`）
- **定位**：明确区分两条应用赛道——**赛道 1：纯单谱零参照（`gate / robust`）**；**赛道 2：少量同批 QC/无标签参照（`cross`）**。
- **实验设计**：复用 `path_readout_20261226/replicas/draw.py` 抽样框架，冻结来源投影、模型与融合权重，对同一批查询样本构造嵌套的 **5 / 10 / 20 份参照**（严格排除查询自身；北京胰总样本 17 份仅测 5 / 10 份）：
  - 分三类参照来源单独报告：**无标签混样**、**仅健康对照**、以及**天津早批作晚批参照** vs **混批参照**；
  - 每档重复 ≥20 次抽样，报告 AUC/ACC 均值、标准差及单样本翻判率。
- **额外诊断（杭州 `multi=0` 限制）**：单独验证在胰腺癌方向允许单主研究内折估计 `α`（或固定保守小权重如 `α = 0.25`）时，`cross` 在杭州上是否能把 `robust`（0.5090）拉向 `root`（0.5507）及以上。

### 2. 真正零接触外部盲测集封存规则
- 本地 154 项库已证实“严格零接触队列 = 0”。
- **准入硬规则**：从 MetaboLights / Metabolomics Workbench / MassIVE 挑选 **1–2 个不在 154 项登记号列表内**的公开血清/血浆 LC-MS 癌症队列（优先胰腺癌、肺癌或肾癌），登记原始来源与哈希后即刻封存；**在阶段一、二彻底冻结全部特征、超参与切点前，严禁查看标签或运行任何评估**。

---

## 三、阶段三设计：可追溯“质谱通路证据卡” + RAG + Qwen 循证 CoT

不强求黑盒 `32×256` 前缀直接取代 `gate/cross` 做统计分类，而是基于本地已核实的 **`panel_i.summaries` 路由前 `256×9` 描述（与 `assets/schema.json` 256 条 `hsa` 顺序严格一致）**，搭建可追溯、可反作弊评测的四层架构。

### 1. 质谱通路证据卡数据结构（`spectral_evidence_card_v1`）
在路由前直接提取单样本结构化 JSON，作为 RAG 检索与 Qwen CoT 的硬锚点：

```json
{
  "schema_version": "spectral_evidence_card_v1",
  "sample_id": "anonymized_id",
  "acquisition": {
    "medium": "serum | plasma",
    "polarity": "positive | negative",
    "reference_mode": "single_spectrum | qc_batch_n10"
  },
  "quality_control": {
    "raw_fitted_windows": 51728,
    "retained_windows_in_P": 15580,
    "retention_ratio": 0.3012,
    "min_nonzero_peak_intensity": 1100.64,
    "median_neighbors_per_pathway": 4.2,
    "ood_flags": [
      "low_window_retention",
      "upstream_intensity_truncation_suspected",
      "cross_medium_shift_serum_to_plasma"
    ]
  },
  "quantitative_assessment": {
    "model_id": "gate_v1 | cross_qc10_v1",
    "research_margin": 0.14,
    "source_fold_percentile": 0.56,
    "confidence_tier": "low | medium | high",
    "abstain_recommended": true,
    "disclaimer": "研究评分，非校准患病概率，不构成临床诊断"
  },
  "pathway_evidence_top_k": [
    {
      "pathway_index": 12,
      "kegg_id": "hsa00010",
      "pathway_name": "Glycolysis / Gluconeogenesis",
      "fitted_member_windows": 14,
      "valid_member_windows": 21,
      "qualified_neighbor_windows": 6,
      "support_score": 0.67,
      "relative_area_vs_local_neighbors": 0.82,
      "relative_width_vs_local_neighbors": -0.15,
      "model_occlusion_delta": 0.043,
      "evidence_level": "candidate_mz_window_only_not_confirmed_metabolite"
    }
  ]
}
```

**关键语义约束（必须写进代码校验与 Prompt 系统约束）**：
- `research_margin` 严禁包装成“患病概率”；
- `relative_area_vs_local_neighbors` 仅描述相对谱内局部邻近窗的曲线面积偏高/偏低，严禁直接断言“某确证代谢物浓度升高/通路生物活性上调”；
- `model_occlusion_delta` 通过**逐通路遮挡（置零该通路 `256×9` 行后经冻结路由器与读头重算分差）**得到，代表模型归因而非因果机制；
- 当 `ood_flags` 命中高截断、低保留率或跨介质移位且 `confidence_tier == "low"` 时，强制设置 `abstain_recommended = true`。

### 2. 定向知识库与 RAG 设计
- **补齐两块结构化知识库**（替代当前仅 39 条无摘要条目）：
  1. **KEGG 256 通路标准字典**：按 `pathway_compound_detail.csv` 中的 256 个 `hsa` ID 拉取官方 KEGG 通路功能描述与分类层级（固定 JSON 字典，免检索幻觉）；
  2. **癌症血清/血浆代谢组 PubMed 摘要库**：围绕 256 条 `hsa` 通路 × 目标癌种（肺/胰/肾）× `serum/plasma metabolomics` 抓取带**精确 `PMID`、年份、介质、完整 `abstract`** 的文献切块。
- **检索 Query 构造**：直接由 `pathway_evidence_top_k` 中 `|model_occlusion_delta|` 与支持度双高的 Top-3~5 条通路名 + `acquisition.medium` + 目标癌种拼接检索，返回带 `PMID` 原句的证据片段。

### 3. Qwen 小模型循证 CoT 与四路反作弊评测
- **四段式忠实 CoT 模板**：
  1. **测量与质控核查**：逐项读取 `quality_control` 与 `ood_flags`，先判定当前谱是否存在高截断/低覆盖/跨介质风险；
  2. **定量评分边界解读**：复述 `research_margin` 与 `confidence_tier`，若 `abstain_recommended = true` 须显式提示不确定性；
  3. **通路偏离与文献对照**：仅引用 `pathway_evidence_top_k` 和 RAG 命中片段，逐条说明哪些候选通路变化与文献一致、哪些存在冲突或证据不足（每条生物学陈述必须绑定 `[PMID: ...]`）；
  4. **保守研究建议**：给出后续靶向代谢物验证方向或结合常规临床检查的建议，绝不编造病史或下临床诊断。
- **连续 Soft Prefix 的定位（严格以消融结果定去留）**：
  - 先跑通纯文本混合版（`证据卡 + RAG + Qwen`）作为强基线；
  - 若要测试连续前缀，不再裸训旧 `32×256`，改为用**来源折内 OOF 的 `gate` 分数与通路遮挡归因蒸馏对齐后的轻量前缀**，与证据卡并联接入 Qwen。
- **必须执行的四路反作弊评测**：
  - 同一批评测集并列运行：① `真证据卡(+真前缀) + RAG`、② `换谱/换通路证据卡 + RAG`、③ `清零前缀 + 真证据卡 + RAG`、④ `仅定量数字 + RAG`；
  - 分四项指标验收：**分组排序**、**随谱/随通路正确改答率**、**引文支持忠实度（人工/规则核查原句）**、**高缺失/OOD 样本拒答率**。

---

## 四、公开仓库同步项与继续需要本地核查的 4 个问题

### 公开仓库代码修补建议
- 公开版 [encoder/src/data_loader.cpp#L133](../encoder/src/data_loader.cpp#L133) 当前仍为旧常数 `1.007825`，与本地 794 份临床缓存实际使用的 `1.0072764665789` 不一致。建议在补做一次同谱回归校验后同步修复公开源码（避免外部复现者编出偏移版本）。

### 请本地协作者在执行与回复时补充以下 4 项
1. **实验 A / B / C 的完整实测汇总与通过判定**
   - 按上文口径跑完后回传：七研究加权与逐队列 AUC/ACC、95% 配对区间、稳定双胜研究数，以及天津与杭州分项变化。
2. **593 窗共同掩码的来源与全八项队列保留率**
   - 请核查现有 **593 窗掩码**最初是如何生成的（是否取了某些研究的交集）？顺便补齐其余队列（天津、温州、北京肺、肾血清、肾血浆）在 593 窗掩码下的窗口保留比例，确认是不是只有杭州和北京胰损失了大量窗口。
3. **单样本 `256×9` 导出与逐通路遮挡（256 次前向）的工程可行性**
   - 验证从 `panel_i.summaries` 路由前导出 `256×9` + 计算 256 条通路 `occlusion_delta` 的单样本 CPU 耗时；确认能否生成 **2–3 份脱敏示例 `spectral_evidence_card_v1` JSON**（不含真实患者身份与原始谱）用来联调 RAG 与 CoT 模板。
4. **外部盲测队列与 KEGG/PubMed 语料的获取边界**
   - 确认本地服务器是否支持联网下载新的公开 LC-MS 盲测队列、256 条 KEGG 通路注释及 PubMed 摘要；如果本地服务器处于离线/受限环境，请说明所需格式，我可以先在外侧协助整理 KEGG 256 通路官方注释表与公开 PubMed 摘要检索脚本，通过仓库同步过去。
