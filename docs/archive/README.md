# MassLinker 2.0 · 文档导航与历史归档

查当前结论，请先读[终版汇报](../report-final-briefing-20261230.md)。查看交互案例，可从仓库下载[M12 离线演示](../masslinker-spectrum-to-report-demo.html)或[含演示的完整汇报](../report-final-briefing-20261230.html)，保存为 HTML 后双击打开。

早期评测用过不同的队列、参照集和切点。对比结果时先核对留出单位与可用标签数。研究计划记录的是事先约定，实际入组、偏离和失败结果见各阶段报告。

## 按研究问题查阅

| 研究问题 | 主要结果 | 原始汇总 |
|---|---|---|
| 为什么改用全谱，哪些信号能跨医院迁移？ | [全谱通道拆分](replies/reply-bin-ablation-20261227.md) · [冻结 T2 对照](replies/reply-masslinker-audit-t235-20261228.md) | [四面冻结表](replies/fm2-audit-t235-20261228/T2_full.md) |
| 首次外部盲测怎么做，后续哪些分析复用了数据？ | [西班牙首次拆封](replies/reply-m5-msv000092213-blind-20261227.md) · [M7 少样本迁移](replies/reply-acc90-sprint-20261228.md) | [M7 队列得分](replies/m7-acc90-20261228/fewshot_scores.csv) |
| 迁移要多少标签，能否用混检节省采集？ | [M8 固定预算](../milestones/reply-m8-iteration-20261229.md) · [M9 统一比例](../milestones/reply-m9-execution-20261229.md) | [固定 K](../milestones/m8-iteration-20261229/s1_scores.csv) · [统一比例](../milestones/m9-20261229/s1_ratio_scores.csv) · [混检功效](../milestones/m8-iteration-20261229/pool_power.csv) |
| 语料来自哪里，扩容是否提高检索？ | [来源总账](../milestones/m10-stage1-data-provenance-20261229.md) · [M10 扩容](../milestones/reply-m10-execution-20261229.md) · [M11 均衡训练](../milestones/reply-m11-execution-20261229.md) | [均衡对照](../milestones/m11-20261229/s1_balanced_eval.csv) |
| 生成模型是否忠实于证据？ | [M6b 连续前缀](replies/reply-m6b-kv-alignment-20261228.md) · [M12 分工与验收](../milestones/reply-m12-execution-20261230.md) | [M12 原文审核](../milestones/m12-20261230/s1_narrative_v4_eval.csv) |

## 正式里程碑

### M12　[阶段结论](../milestones/reply-m12-execution-20261230.md) · [图表与数据](../milestones/m12-20261230)

- [M12 第一阶段｜程序锁定证据后，Qwen 能否写好研究说明？](../milestones/m12-stage1-decoupled-narrative-20261230.md)
- [合成单谱、完整模型原文与本地 CLI 用法](../milestones/masslinker-spectrum-to-report-demo.md)

### M11　[阶段结论](../milestones/reply-m11-execution-20261229.md) · [图表与数据](../milestones/m11-20261229)

- [M11 阶段 1｜四种扩容采样均未超过本地 T2，保留 v2.2](../milestones/m11-stage1-t2-balanced-ablation-20261229.md)
- [M11 阶段 2｜Qwen3 能否把谱图与文献写成可靠的中文依据？](../milestones/m11-stage2-human-narrative-32b-vs-8b-20261229.md)

### M10　[阶段结论](../milestones/reply-m10-execution-20261229.md) · [图表与数据](../milestones/m10-20261229)

- [M10 阶段一｜哪些谱真正参与过训练](../milestones/m10-stage1-data-provenance-20261229.md)
- [M10 阶段 2｜扩容后保留 T2-v2.2 作为主版本](../milestones/m10-stage2-scaling-t2v23-20261229.md)
- [M10 阶段 3｜Qwen3 的中文依据能否逐项还原证据卡](../milestones/m10-stage3-qwen32b-v2-20261229.md)

### M9　[阶段结论](../milestones/reply-m9-execution-20261229.md) · [图表与数据](../milestones/m9-20261229)

- [M9 阶段一｜每院按相同比例校准，跨院结果如何变化？](../milestones/m9-stage1-unified-ratio-20261229.md)
- [M9 阶段二｜提高初筛灵敏度后，能否兼顾节针与少漏检？](../milestones/m9-stage2-pooled-operating-20261229.md)
- [M9 阶段三｜Qwen 能否把证据卡写成可信的中文说明？](../milestones/m9-stage3-llm-narrative-20261229.md)
- [M9 阶段四｜有多少本地原谱能扩容，哪些新队列可以盲测？](../milestones/m9-stage4-data-assets-audit-20261229.md)

### M8　[阶段结论](../milestones/reply-m8-iteration-20261229.md) · [图表与数据](../milestones/m8-iteration-20261229)

- [M8 阶段一｜同源先验下，T2 给跨院迁移增加了多少信息？](../milestones/m8-stage1-prior-map-20261229.md)
- [M8 阶段二｜解开 EMA 束缚之后，深度头能超过线性迁移吗？](../milestones/m8-stage2-deep-transfer-20261229.md)
- [M8 阶段三｜混检节省多少针，又漏掉多少病例？](../milestones/m8-stage3-pooled-screening-20261229.md)

## 历史示范与阶段汇报

| 日期及版本 | 静态演示 | 文字记录 |
|---|---|---|
| 12 月 29 日 · v3 | [单文件 HTML](old-demos/qwen-demo-20261229-v3.html) | [阅读 Markdown](old-demos/qwen-demo-20261229-v3.md) |
| 12 月 29 日 · v2 | [单文件 HTML](old-demos/qwen-demo-20261229-v2.html) | [阅读 Markdown](old-demos/qwen-demo-20261229-v2.md) |
| 12 月 29 日 · v1 | [单文件 HTML](old-demos/qwen-demo-20261229.html) | [阅读 Markdown](old-demos/qwen-demo-20261229.md) |
| 12 月 28 日 · 初版 | [单文件 HTML](old-demos/qwen-demo-20261228.html) | [阅读 Markdown](old-demos/qwen-demo-20261228.md) |
| 12 月 28 日 · 阶段汇报 | [单文件 HTML](briefings/report-final-briefing-20261228.html) | [阅读 Markdown](briefings/report-final-briefing-20261228.md) |

- [12 月 28 日汇报底稿](briefings/briefing-pack-v2-20261228.md) · [聚合数据与图](briefings/briefing-20261228) · [论文补测报告](briefings/reply-manuscript-alignment-20261228.md) · [论文补测附表](briefings/briefing-20261228/manuscript)
- [12 月 27 日原始阶段汇报](briefings/report-briefing-20261227.md) · [原始图表](briefings/briefing-20261227)

## 分类目录

各组可展开。保留原文件名，适合按旧版名称检索。

<details>
<summary>冻结对照、外测与模型复核 · 27 篇 · 含 M1–M7 及 FM2 系列</summary>

- [MassLinker-FM 过夜实验｜阶段一 · 无标签选模](replies/fm2-overnight-stage1-20261227.md)　`fm2-overnight-stage1-20261227`
- [MassLinker-FM 过夜实验｜阶段二 · 冻结验收门禁](replies/fm2-overnight-stage2-20261227.md)　`fm2-overnight-stage2-20261227`
- [FM v2.2 第一阶段｜保留位置改善检索，有效秩仍未过线](replies/fm2-triplet-stage1-20261228.md)　`fm2-triplet-stage1-20261228`
- [FM v2.2 第二阶段｜四面冻结验收](replies/fm2-triplet-stage2-20261228.md)　`fm2-triplet-stage2-20261228`
- [M7｜跨院迁移要多少本地标注，才能达到 90% 准确率？](replies/reply-acc90-sprint-20261228.md)　`reply-acc90-sprint-20261228`
- [0.5 Da 通道消融、肺癌反向排序与 gate 分数融合](replies/reply-bin-ablation-20261227.md)　`reply-bin-ablation-20261227`
- [0.5 Da 全谱与 KEGG 通路的换值验证和切点校准](replies/reply-bin-verification-20261227.md)　`reply-bin-verification-20261227`
- [固定读出、来源内选参和全谱分箱](replies/reply-breakthrough-action12-20261227.md)　`reply-breakthrough-action12-20261227`
- [MassLinker-FM v2｜无 RT 全谱语料与四面线性基线](replies/reply-fm2-corpus-20261227.md)　`reply-fm2-corpus-20261227`
- [MassLinker-FM 夜间结论｜能部分识别同一标本，仍难预测它的代谢偏差](replies/reply-fm2-overnight-20261227.md)　`reply-fm2-overnight-20261227`
- [MassLinker-FM v2｜384 个位置的全谱预训练与冻结验收](replies/reply-fm2-pretrain-20261227.md)　`reply-fm2-pretrain-20261227`
- [MassLinker-FM v2.2 实验总结｜预训练的收益在哪里](replies/reply-fm2-triplet-20261228.md)　`reply-fm2-triplet-20261228`
- [七研究与杭州的 0.5 Da 分箱评测](replies/reply-full7-bins-20261227.md)　`reply-full7-bins-20261227`
- [恒等残差的实测结果与 M2 决定](replies/reply-m2-decision-20261227.md)　`reply-m2-decision-20261227`
- [M2 双路融合复核报告](replies/reply-m2-lockin-20261227.md)　`reply-m2-lockin-20261227`
- [M4 第一步 · 双轨折外证据卡和双层文献检索](replies/reply-m4-cards-rag-20261227.md)　`reply-m4-cards-rag-20261227`
- [M4 封版复验 · Qwen3-8B 与三肺 Rule A0](replies/reply-m4-freeze-20261227.md)　`reply-m4-freeze-20261227`
- [M4 第二步 · Qwen3-8B 双轨证据卡与四路反作弊评测](replies/reply-m4-qwen-cot-20261227.md)　`reply-m4-qwen-cot-20261227`
- [M5 外部盲测候选重选｜公开登记、原件前缀与独立性](replies/reply-m5-candidates-20261227.md)　`reply-m5-candidates-20261227`
- [M5 第一步｜ST001937 入库资格与三肺开发谱回放](replies/reply-m5-intake-20261227.md)　`reply-m5-intake-20261227`
- [M5 西班牙肺癌血清外部盲测｜一次性拆封结果](replies/reply-m5-msv000092213-blind-20261227.md)　`reply-m5-msv000092213-blind-20261227`
- [M6b｜八槽连续谱前缀能否改善跨院分类、识别错配？](replies/reply-m6b-kv-alignment-20261228.md)　`reply-m6b-kv-alignment-20261228`
- [MassLinker 1.0 复用核查与 T2、T3、T5 冻结补测](replies/reply-masslinker-audit-t235-20261228.md)　`reply-masslinker-audit-t235-20261228`
- [对六个核查问题的回复与阶段一验证](replies/reply-p0-20261226.md)　`reply-p0-20261226`
- [MassLinker 2.0 原谱体检与四个评测面的统一基线](replies/reply-phase0-baseline-20261226.md)　`reply-phase0-baseline-20261226`
- [M6｜冻结 T2 × Qwen3-8B 连续代谢前缀试点](replies/reply-qwen-kv-pilot-20261228.md)　`reply-qwen-kv-pilot-20261228`
- [阶段一收尾报告｜曲线贡献、路由预训练与跨仪器窗口](replies/reply-stage1-closeout-20261226.md)　`reply-stage1-closeout-20261226`

附表与资源　[fm2-audit-t235-20261228](replies/fm2-audit-t235-20261228) · [fm2-pretrain-20261227](replies/fm2-pretrain-20261227) · [fm2-triplet-20261228](replies/fm2-triplet-20261228) · [m6-qwen-kv-20261228](replies/m6-qwen-kv-20261228) · [m6b-kv-align-20261228](replies/m6b-kv-align-20261228) · [m7-acc90-20261228](replies/m7-acc90-20261228) · [stage1-20261226](replies/stage1-20261226)

</details>

<details>
<summary>检索、证据与许可 · 8 篇 · 检索、逐句复核和通路解释范围</summary>

- [折外证据卡的文献去重与用途核查](evidence/evidence-card-binding-20261227.md)　`evidence-card-binding-20261227`
- [检索到通路词后，原句还说了什么](evidence/evidence-context-20261227.md)　`evidence-context-20261227`
- [冻结 FM 的通路排名有多大程度取决于遮挡方式？](evidence/evidence-fm-occlusion-20261227.md)　`evidence-fm-occlusion-20261227`
- [通路书目与折外证据卡的本地检索核验](evidence/evidence-index-20261227.md)　`evidence-index-20261227`
- [本地知识索引与通路证据卡核验](evidence/evidence-pipeline-20261226.md)　`evidence-pipeline-20261226`
- [三篇已复核文献分别能说明什么](evidence/evidence-scope-20261227.md)　`evidence-scope-20261227`
- [同一张谱换训练名单，通路解释还能复现吗](evidence/evidence-stability-20261227.md)　`evidence-stability-20261227`
- [KEGG 缺项核查与血样文献逐句复核](evidence/evidence-strict-20261227.md)　`evidence-strict-20261227`

</details>

<details>
<summary>早期通路基模 · 42 篇 · 原谱体检、窄窗实验及负对照</summary>

- [采集顺序、扫描次数与通路位置对照](legacy-fm/fm-acquisition-controls-20261227.md)　`fm-acquisition-controls-20261227`
- [逐通路训练有符号余弦，能保住跨测法的样本差异吗？](legacy-fm/fm-angle-20261227.md)　`fm-angle-20261227`
- [相同极性里的不同测法与排除后的首轮对照](legacy-fm/fm-assay-qc-20261227.md)　`fm-assay-qc-20261227`
- [均衡研究权重后，冻结通路表征能保留更多样本差异吗？](legacy-fm/fm-balanced-20261227.md)　`fm-balanced-20261227`
- [五项质谱测量进入同一层后，哪部分影响了跨极性匹配？](legacy-fm/fm-channel-check-20261227.md)　`fm-channel-check-20261227`
- [只比较双方测到的曲线，跨研究排序有没有改善？](legacy-fm/fm-common-20261227.md)　`fm-common-20261227`
- [观测稀疏和通路压缩分别影响了多少同源检索](legacy-fm/fm-coverage-retrieval-20261227.md)　`fm-coverage-retrieval-20261227`
- [同窗配对训练后，单谱恢复更准，样本差异仍难预测](legacy-fm/fm-differences-20261227.md)　`fm-differences-20261227`
- [跨极性差向量对齐，为什么训练变好而检索没有改善？](legacy-fm/fm-direction-20261227.md)　`fm-direction-20261227`
- [去掉通路间的冗余，能否改善跨研究排序](legacy-fm/fm-domain-20261227.md)　`fm-domain-20261227`
- [五项逐窗输入的首轮训练与四面冻结评测](legacy-fm/fm-five-profiles-20261227.md)　`fm-five-profiles-20261227`
- [遮住相同的位置，模型能恢复两张谱之间的差异吗？](legacy-fm/fm-fixed-support-20261227.md)　`fm-fixed-support-20261227`
- [让通路表示保留谱间相似性，首轮同设备对照](legacy-fm/fm-geometry-20261227.md)　`fm-geometry-20261227`
- [保留谱间相似度的通路模型，训练十轮后的四面结果](legacy-fm/fm-geometry-ten-20261227.md)　`fm-geometry-ten-20261227`
- [条件流能补回样本差异吗？](legacy-fm/fm-guarded-20261227.md)　`fm-guarded-20261227`
- [不输入曲线强度，单凭哪些窗可见能预测多少？](legacy-fm/fm-input-controls-20261227.md)　`fm-input-controls-20261227`
- [对比目标改变了哪些通路信息](legacy-fm/fm-layer-audit-20261227.md)　`fm-layer-audit-20261227`
- [在逐窗模型中加入局部对照，跨研究表现是否改善](legacy-fm/fm-local-profiles-20261227.md)　`fm-local-profiles-20261227`
- [跨极性配对加上固定余量，跨研究分类有进步吗？](legacy-fm/fm-margin-20261227.md)　`fm-margin-20261227`
- [保留相同数量的窗，删除位置如何影响曲线检索？](legacy-fm/fm-mask-stress-20261227.md)　`fm-mask-stress-20261227`
- [逐窗输入的通路编码器在哪一步丢掉同源信息](legacy-fm/fm-member-encoder-20261227.md)　`fm-member-encoder-20261227`
- [逐窗预测比研究背景更准，为什么检索反而变差](legacy-fm/fm-member-targets-20261227.md)　`fm-member-targets-20261227`
- [逐窗信息与跨极性检索的顺序混杂](legacy-fm/fm-members-order-20261227.md)　`fm-members-order-20261227`
- [从通路投影到末层，样本差异在哪里变弱？](legacy-fm/fm-metric-20261227.md)　`fm-metric-20261227`
- [用训练侧原生扫描矩辅助预训练，收益集中在模拟删窗](legacy-fm/fm-native-auxiliary-20261227.md)　`fm-native-auxiliary-20261227`
- [乳腺原生矩的预处理接触与大库弱窗核验](legacy-fm/fm-native-control-20261227.md)　`fm-native-control-20261227`
- [用实测窗训练条件恢复，跨研究分类有没有改善？](legacy-fm/fm-observation-20261227.md)　`fm-observation-20261227`
- [固定可见位置后，还能从曲线找回同一来源吗](legacy-fm/fm-pair-match-20261227.md)　`fm-pair-match-20261227`
- [研究均衡训练前，先检查每项研究的实际配对份额](legacy-fm/fm-pair-weights-20261227.md)　`fm-pair-weights-20261227`
- [增加真实跨极性配对，能否找回同一标本](legacy-fm/fm-pairing-20261227.md)　`fm-pairing-20261227`
- [旧路由为何集中在少数通路，冻结基模能否读出生理差异](legacy-fm/fm-pathway-prior-20261227.md)　`fm-pathway-prior-20261227`
- [面积和时间重心能否跨研究迁移](legacy-fm/fm-profile-channels-20261227.md)　`fm-profile-channels-20261227`
- [MassLinker-FM 的输入、遮挡和首轮对照](legacy-fm/fm-prototype-20261226.md)　`fm-prototype-20261226`
- [前四轮的损失下降，来自哪些信息](legacy-fm/fm-reconstruction-20261227.md)　`fm-reconstruction-20261227`
- [真实三次进样，模型还认得同一份标本吗](legacy-fm/fm-repeats-20261227.md)　`fm-repeats-20261227`
- [改变遮挡和恢复任务，对检索与跨研究分类分别有什么影响](legacy-fm/fm-restoration-20261227.md)　`fm-restoration-20261227`
- [MassLinker-FM 首轮预训练与跨研究验证](legacy-fm/fm-results-20261226.md)　`fm-results-20261226`
- [把逐窗测量保留在通路里，能否补回分类损失？](legacy-fm/fm-retained-20261227.md)　`fm-retained-20261227`
- [从训练开始就去掉状态加法，能否改善真实跨极性检索](legacy-fm/fm-state-retrain-20261227.md)　`fm-state-retrain-20261227`
- [按训练研究规模加权，哪些研究得到了改善](legacy-fm/fm-study-weights-20261227.md)　`fm-study-weights-20261227`
- [MassLinker-FM 十轮结果与下一步判断](legacy-fm/fm-ten-epochs-20261227.md)　`fm-ten-epochs-20261227`
- [删除目标通路的成员窗后，重建还能改善吗](legacy-fm/fm-window-removal-20261227.md)　`fm-window-removal-20261227`

附表与资源　[phase0-20261226](legacy-fm/phase0-20261226)

</details>

<details>
<summary>原始执行单 · 30 篇 · 按预登记版本保留</summary>

- [M7｜冲击 90% ACC 攻坚执行单（两阶段跨院微调 · A+B 训练 → 少量 C 加噪微调 → C 留出测试）](plans/plan-acc90-sprint-20261228.md)　`plan-acc90-sprint-20261228`
- [紧急纠偏与破局执行单 · 打破 0.52 死循环，完成 M2 决断并推进 M4](plans/plan-breakthrough-20261227.md)　`plan-breakthrough-20261227`
- [阶段汇报总数据包与图表制作执行单（纯 CPU） · 补齐同队列 8:2 对照、全套汇报图表、真实 Loss 曲线与问答总报告](plans/plan-briefing-pack-20261227.md)　`plan-briefing-pack-20261227`
- [阶段总结汇报底稿与全套图表汇总执行单](plans/plan-final-briefing-pack-20261228.md)　`plan-final-briefing-pack-20261228`
- [MassLinker-FM v2（新一代全谱深度基模）总规划与第一步执行单 · 100% TIC 无 RT 大库原谱盘点与盲提取](plans/plan-fm2-corpus-20261227.md)　`plan-fm2-corpus-20261227`
- [MassLinker-FM v2.1｜10 小时夜间目标模式执行单（无泄漏四阶段闭环）](plans/plan-fm2-overnight-20261227.md)　`plan-fm2-overnight-20261227`
- [MassLinker-FM v2 第二步执行单（单卡 RTX 6000D） · 在 100% TIC 无 RT 大库上预训练通路+全谱双区深度 latent 基模](plans/plan-fm2-pretrain-20261227.md)　`plan-fm2-pretrain-20261227`
- [MassLinker-FM v2.2｜位置保持 Triplet 预训练 + 已封存夜间优胜模型冻结验收执行单](plans/plan-fm2-triplet-20261228.md)　`plan-fm2-triplet-20261228`
- [战略转向执行单 · 彻底告别 0.03% TIC 旧缓存，全面验证“全谱 100% TIC 非靶向分箱”破局主线](plans/plan-fullspectrum-pivot-20261227.md)　`plan-fullspectrum-pivot-20261227`
- [M10 续跑执行单｜合法隔离扩容重训 T2-v2.3 + 复用 M9 纯 PyTorch 链修顺 Qwen3-32B v2](plans/plan-m10-cont-scaling-and-32b-20261229.md)　`plan-m10-cont-scaling-and-32b-20261229`
- [M10 直接执行单（最终版）｜划清数据来源血统（本地原有 vs 网上后下）+ 修顺大模型中文诊断依据](plans/plan-m10-scaling-and-32b-20261229.md)　`plan-m10-scaling-and-32b-20261229`
- [M11 直接执行单｜均衡采样重训 T2-v2.3 终审 + 真正“像人话”的因果推理依据与 32B vs 8B 真实代差评测](plans/plan-m11-balanced-t2-and-human-llm-20261229.md)　`plan-m11-balanced-t2-and-human-llm-20261229`
- [M12 直接执行单｜程序-模型分工升级 Qwen3-32B 人话诊断说明 + 端到端“给质谱图 → 出诊断说明”可视化 Demo + 终版汇报合集](plans/plan-m12-spectrum-to-report-demo-20261230.md)　`plan-m12-spectrum-to-report-demo-20261230`
- [M2 最终定型单任务 · 修复单来源内折权重塌陷，锁定 MassLinker 2.0 双轨定量底座](plans/plan-m2-lockin-20261227.md)　`plan-m2-lockin-20261227`
- [M2 正式封版裁决与 M4 第一步执行单 · 导出双轨折外证据卡（v2）并升级 2,317 篇文献双层 RAG](plans/plan-m4-cards-rag-20261227.md)　`plan-m4-cards-rag-20261227`
- [M4 收口封版执行单（单卡 RTX 6000D） · 修复清零弃权与边界分级尾差，并封存可部署版双轨+Qwen 推理包](plans/plan-m4-freeze-20261227.md)　`plan-m4-freeze-20261227`
- [M4 第二步执行单（单卡 RTX 6000D） · Qwen-8B 循证 CoT + 双层文献 RAG 与四路反作弊核验](plans/plan-m4-qwen-cot-20261227.md)　`plan-m4-qwen-cot-20261227`
- [M5 盲测候选重选执行单（纯 CPU） · 排查公开 LC-MS 原始谱库，锁定可核验的全新肺/胰/肾外部盲测队列](plans/plan-m5-candidate-search-20261227.md)　`plan-m5-candidate-search-20261227`
- [M5 拆封前协议修订授权单（零结局接触修订） · 剔除 1 例访视冲突编号并锁定 MSV000092213 三套色谱/提取评测面](plans/plan-m5-msv000092213-amendment-20261227.md)　`plan-m5-msv000092213-amendment-20261227`
- [M5 正式外部盲测预登记与一次性拆封执行单 · 欧洲西班牙肺癌血清队列 MSV000092213](plans/plan-m5-msv000092213-blind-20261227.md)　`plan-m5-msv000092213-blind-20261227`
- [M4 正式封版与 M5 第一步执行单 · 外部盲测预登记锁定、ST001937 资格核查与零结局接触盲提取](plans/plan-m5-st001937-intake-20261227.md)　`plan-m5-st001937-intake-20261227`
- [M6b｜打破文本捷径 · 同口径 LODO 连续 K/V 对齐与跨模态冲突检测执行单](plans/plan-m6b-kv-alignment-20261228.md)　`plan-m6b-kv-alignment-20261228`
- [M8｜长程自治迭代执行单（跨院 90% ACC 突破 + 修复深度头僵死 + 2/3/5/10 人混检干湿预研）](plans/plan-m8-long-iteration-20261228.md)　`plan-m8-long-iteration-20261228`
- [M9 直接执行单｜统一比例跨院评测、混血高灵敏度修正、大模型自然语言依据升级与可用数据深挖](plans/plan-m9-execution-20261229.md)　`plan-m9-execution-20261229`
- [M9｜统一微调比例重评 + 混血高灵敏度工作点 + Qwen 大模型自然语言诊断依据 + 全盘可用数据深挖](plans/plan-m9-ratio-pool-qwen-data-20261229.md)　`plan-m9-ratio-pool-qwen-data-20261229`
- [下一阶段执行单｜对齐《manuscript4nature》多癌种 Transformer 与 MassLinker LLM 拼图](plans/plan-manuscript-alignment-20261228.md)　`plan-manuscript-alignment-20261228`
- [MassLinker 2.0 总体对齐蓝图、阶段一收尾实验与 ［256, D］ 基模训练计划](plans/plan-p0-closeout-20261226.md)　`plan-p0-closeout-20261226`
- [阶段一评审反馈与下一阶段详细执行规划（Phase 0 体检 + Phase 1 ［256, D］ 基模）](plans/plan-phase0-phase1-20261226.md)　`plan-phase0-phase1-20261226`
- [Qwen3-8B 临床证据报告真实输出 Demo 演示执行单（先做展示，不耽误 M7）](plans/plan-qwen-demo-20261228.md)　`plan-qwen-demo-20261228`
- [M6｜MassLinker-FM v2.2（T2 Triplet 512 × 128）× Qwen3-8B 跨模态 K/V 试点执行单](plans/plan-qwen-kv-pilot-20261228.md)　`plan-qwen-kv-pilot-20261228`

</details>

<details>
<summary>历史状态与交接 · 3 篇 · 仅反映当时进度</summary>

- [MassLinker latent 交接核查](notes/handoff-20261226.md)　`handoff-20261226`
- [代谢表征能否跨研究保留个体差异？](notes/progress.md)　`progress`
- [交接核查回复 · 深度诊断、下一步建议与继续提问](notes/review-and-next-20261226.md)　`review-and-next-20261226`

</details>

## 复核旧版本

M13 重排了公开文档路径。文中指向文件和图表的链接已更新，执行单中的历史命令、输出位置与摘要仍按实验当日记录。使用依赖旧目录的历史程序时，请对照[重排前文档快照](https://github.com/six-ssp/masslinker_latent/tree/da70a25ca4921344dff870ee82b105b6d1898384/docs)，核验当时文件。

例如 [v2_reference.py](https://github.com/six-ssp/masslinker_latent/blob/da70a25ca4921344dff870ee82b105b6d1898384/reports/phase0_baseline_20261226/fm2_overnight_v2/src/masslinker_latent/fm2/v2_reference.py) 按固定路径读取[当时的原始表](https://github.com/six-ssp/masslinker_latent/blob/da70a25ca4921344dff870ee82b105b6d1898384/docs/reply-fm2-pretrain-20261227.md)，并要求 SHA-256 为 `2fd7c6c90ad437d6283d978718903a549f9a4cc583f31956179de77b8f38130a`。[当前归档版](replies/reply-fm2-pretrain-20261227.md)更新了文档链接，仍保留原始结果数值。
