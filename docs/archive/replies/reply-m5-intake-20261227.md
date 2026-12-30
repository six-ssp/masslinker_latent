# M5 第一步｜ST001937 入库资格与三肺开发谱回放

2026-12-27 · 依据 [事前登记与执行单](../plans/plan-m5-st001937-intake-20261227.md)（`5b9d25e`）和 [M4 冻结记录](reply-m4-freeze-20261227.md)（`6ff0be1`）

**入库判定为不通过，停止在 M5 第一步。** 本次核实的 1,162 个非 QC 包内原件全部指向气相色谱 TSQ 8000。未找到本方案需要的正离子 LC-MS 原件。即使将来补齐文件，仍需解决招募中心和受试者的跨库核验。三项外部研究均未运行预测、生成证据卡或计算任何结局指标。冻结权重、标准差、方向及切点未改动。

| 核查 | 结论 | 依据 |
|---|---|---|
| 研究登记 | 直接交集为 0 | 154 项预训练库、主研究 7 项、杭州 1 项、乳腺 4 项合并去重共 159 项 |
| 招募中心和受试者 | 无法确认零重叠 | 作者单位不能替代逐例招募台账，研究内标识不能跨库确认身份 |
| 物理入口 | 不满足 | 1,162/1,162 个文件头呈 TSQ 8000、TRACE 1300 与 GC 组合，0 个出现 Q Exactive 或 Orbitrap 标记 |
| 无标签特征 | 0 份可入库 | 未生成盲测特征，未用零向量代替缺失文件 |
| 文献隔离 | 已补充并封存 | 新增机构规则拦截 1 篇，检索候选和引用的排除交集均为 0 |
| 开发集回放 | 归档兼容配置通过，默认配置未通过 | 5 份开发谱 × 3 种参照条件，最大 A0 绝对差 1.027 × 10⁻⁸，0 次翻号 |

## 1. 为什么 1,160 份登记没有转成 LC-MS 特征

[登记摘要](https://www.metabolomicsworkbench.org/rest/study/study_id/ST001937/summary)列出 1,160 份。[AN003150 的分析信息](https://www.metabolomicsworkbench.org/rest/study/study_id/ST001937/analysis)在同一记录里同时列出 Thermo TSQ 8000 和 Q Exactive Orbitrap、EI/ESI，离子模式为 POSITIVE。这个字段无法证明每个压缩包内的是正离子液相数据。

本轮先比对[文件清单](https://www.metabolomicsworkbench.org/rest/study/study_id/ST001937/files)、[包大小](https://www.metabolomicsworkbench.org/rest/study/study_id/ST001937/rawdatasize)及[官方下载页](https://www.metabolomicsworkbench.org/data/DRCCStudySummary.php?Mode=SetupRawDataDownload&StudyID=ST001937)。独立读取 6 个 ZIP/ZIP64 中央目录，跳过文件夹。5 个非 QC 包的压缩文件共 19,547,565,512 字节。按中央目录定位并核对各成员的本地头、压缩格式和文件名，用 HTTPS Range 逐个读取 16 KiB 前缀，解压上限为 250,000 字节。记录每次响应前缀的 SHA-256 和技术标记，不导出文件名。前缀合计 19,038,208 字节，不含目录流量和重复探测。

| 官方分包 | RAW 文件 | 与登记技术键精确匹配 | TSQ / TRACE / GC 组合 | 符合正离子 LC-MS 入库条件 |
|---|---:|---:|---:|---:|
| JY3 | 442 | 439 | 442 | 0 |
| SH24 | 128 | 128 | 128 | 0 |
| SZ1 | 184 | 184 | 184 | 0 |
| WH1 | 46 | 46 | 46 | 0 |
| XH3 | 362 | 362 | 362 | 0 |
| 非 QC 合计 | 1,162 | 1,159 | 1,162 | 0 |
| QC1 | 291 | 0 | 整包排除，未检查原件头 | 0 |

- 1,162 个非 QC 文件均识别出 Thermo Finnigan 文件签名，前缀中均有 TSQ 8000、TRACE 1300、GC 和 electron 字样，均无 Q Exactive / Orbitrap 字样。该硬件组合对应气相系统，见 [Thermo 的 TSQ 8000 系列技术说明](https://documents.thermofisher.com/TFS-Assets/CMD/Specification-Sheets/ps-10377-tsq-8000-evo-gc-ms-ps10377-en.pdf)。**这个判断只覆盖本次核实的公开归档**，不推断原研究没有实施液相实验。
- 技术核对只投影文件键和登记内样本键，统一大小写、路径及扩展名。1,160 个唯一登记键精确匹配 1,159 个，余下 1 个无文件、3 个文件无登记。没有按行号、相似名称、前导零或进样顺序强配。5 个分包仅用作归档分区，无法核实它们与逐例招募中心的对应关系。
- QC1 已排除。其余文件名中没有检出预设的空白、混池或重复针标记，归一化文件名重复数为 0，文件大小与目录 CRC 的组合也无重复。这些检查不能证明生物样本唯一，不能排除未标注的重复针。所有非 QC 条目在方法核查时均被排除。
- 仪器头核查成功率为 100%。未对不合格文件进行全量解压、全文件 CRC 核验、MS1 解析或模型推理。**MS1 可解析率、每针扫描数、m/z 分位数、非空格数、1,828 窗 TIC 占比及非零窗数均无合格分母，记为未测。** 未把缺少液相输入归为低覆盖或缺峰。

## 2. 身份、中心与标签隔离

| 本地集合 | 登记数 | ST001937 | MTBLS14248 | ST002498 |
|---|---:|---:|---:|---:|
| 预训练 | 154 | 0 | 0 | 0 |
| 七项主研究 | 7 | 0 | 0 | 0 |
| 杭州 | 1 | 0 | 0 | 0 |
| 乳腺 | 4 | 0 | 0 | 0 |
| 去重总计 | 159 | 0 | 0 | 0 |

1. 另核对本地前作登记、增补批次、旧背景清单、1,574 项 MetaboLights 工作簿和 65 个历史 Workbench 研究对应的 60 个项目。已掌握的登记及关联标识未命中。历史路径或目录索引存在并不表示进入预训练，不能把“登记交集为零”扩大成“从未被任何脚本索引”。
2. 159 项中 156 项可核对研究级文本。缺少完整文本的为 MSV000087756、MSV000097229、Zenodo15409053。以 [PMID 36036299 的机构信息](https://pubmed.ncbi.nlm.nih.gov/36036299/)核对江阴、苏州、上海九院、武汉大学人民医院和上海新华医院的名称与别名，可查文本中未命中五院明确名称。5 项命中上级单位 Nanjing Medical University，分别为 ST003579、ST003894 至 ST003897。**同一上级大学不足以判同院，未命中医院名也不足以判不同院。**
3. 本地 100 项 MetaboLights 表头中 11 项有研究内人员字段，未找到可统一使用的中心列。37 项共 18,135 张采集视图明确采用了伪名化。54 项 Workbench 的样本键作用域限于研究。未取得可合法跨项目匹配的统一人员键或经托管方验证的去重证明。没有尝试用病健、年龄或其他个体字段反推身份。
4. 含混合字段的官方响应按原字节隔离至本机私有目录 `private/outcomes_sealed.json`，写入收据后文件权限设为 `000`，父目录只许所有者读和进入。采用文件权限隔离，未声称加密。技术核对从同摘要响应只取登记号、技术文件键和本地样本键。未向特征、模型或统计程序提供结局值，未按结局分组，也没有执行盲测打分。公开报告不包含原响应、逐例标识或配对表。

## 3. 文献隔离复核

原清单已经有三个研究登记号与下列 4 个 PMID，明确列出的 DOI 仅有一条。保留原库和原清单，另加只读策略，避免破坏已封存的 M4 摘要。对既有登记关联记录和指定论文均按保守口径列入排除，不要求它们彼此为独立研究。

| 对象 | 研究及项目标识 | 补全排除的 DOI 和文献 |
|---|---|---|
| ST001937 | PR001226、AN003150 | [数据 · 10.21228/M87H88](https://doi.org/10.21228/M87H88) · [36036299 · 10.1007/s11306-022-01929-0](https://doi.org/10.1007/s11306-022-01929-0) · [41157417 · 10.3390/s25206363](https://doi.org/10.3390/s25206363) |
| MTBLS14248 | MTBLS14248 | [42100429 · 10.3389/fonc.2026.1797408](https://doi.org/10.3389/fonc.2026.1797408) · [官方调查表](https://ftp.ebi.ac.uk/pub/databases/metabolights/studies/public/MTBLS14248/i_Investigation.txt) DOI 栏为空，MHD 与按登记号查 DataCite 也未检出独立数据 DOI |
| ST002498 | PR001613、AN004654 至 AN004657 | [数据 · 10.21228/M86H7K](https://doi.org/10.21228/M86H7K) · [40137139 · 10.3390/metabo15030174](https://doi.org/10.3390/metabo15030174) |

- 追加层固定 13 个登记号、项目号、分析号及 PMC 号，另有 4 个 PMID、6 个 DOI、46 个中英文机构别名。有效拒检 PMID 由 341 增至 342。新增拦截来自上级机构匹配，不能据此推断受试者重叠。
- 只读核对 2,295 篇库内记录和 22 篇仅目录记录。可检索数从 2,289 降至 2,288。两版索引的 1,286 个候选 PMID 一致。用 256 条公开通路 × 两种介质做 512 次固定单键查询，360 次有结果，522 个引文定位全部通过回溯，涉及 201 个 PMID，排除交集为 0。这是索引测试，未构建任何盲测卡。未登记衍生研究或未披露的机构关系无法通过关键词穷尽。
- M5 读取必须经 [open_guarded](../../../masslinker_latent/llm/rag_guard.py)，同时核对旧库和追加层摘要。调用旧入口不会自动应用新增限制。

## 4. 两项跨癌种候选的公开可获取性

| 研究 | 登记与采集信息 | 本次核实范围 | 资格边界 |
|---|---|---|---|
| [MTBLS14248](https://www.ebi.ac.uk/metabolights/MTBLS14248) | [MHD 元数据](https://ftp.ebi.ac.uk/pub/databases/metabolights/studies/public/MTBLS14248/MTBLS14248.mhd.json)登记 28 名受试者、28 份血清。反相液相，Agilent 1290 + SCIEX TripleTOF 6600，正负各 28 针 | [原始文件目录](https://ftp.ebi.ac.uk/pub/databases/metabolights/studies/public/MTBLS14248/FILES/RAW_FILES/)下 56/56 个 ZIP 末尾各取 4 KiB，目录均有成对的 `.wiff` 与 `.wiff.scan` | 文件目录可读，未解压或验证 MS1 转换。双极性不能算作 56 人 |
| [ST002498](https://www.metabolomicsworkbench.org/rest/study/study_id/ST002498/summary) | 580 份血浆。[分析记录](https://www.metabolomicsworkbench.org/rest/study/study_id/ST002498/analysis)列出 Q Exactive Orbitrap，C18 正离子两项、C18 负离子和 HILIC 负离子各一项 | [文件目录](https://www.metabolomicsworkbench.org/rest/study/study_id/ST002498/files)与[大小清单](https://www.metabolomicsworkbench.org/rest/study/study_id/ST002498/rawdatasize)仅列一个 19,013,799 字节补充包。仅读目录，含 2 个表格、1 个文档及目录和系统项，未打开内容 | 在所查入口未见原始 MS1 文件，无法确认其他渠道 |

两项仅核对公开技术元数据和归档目录，未下载整包、解析样本表、做特征提取或运行模型。均不替代预登记的肺部外部研究。

## 5. 三肺开发集回放与入口偏差

**默认构建不通过。按历史采集和编码约定回放后，公开源码与历史二进制均通过。** 以下差值只来自已使用过的开发谱。旧包留有开发特征和重载误差汇总，未找到逐例历史分数表。因此本次以同一冻结读出重算归档特征的结果为基准。这个比较能发现从原谱到读出的数值漂移，不能证明任意新仪器、文件转换器或历史全体样本都能逐位重现。

### 5.1 样本和固定比较条件

- 在 M4 重载名单中核实三院各 12 个位置，共 36/36 与历史来源名单顺序一致。固定种子 `20261227` 分中心抽 5 份，核对原件摘要和分析扫描数。共 **4 份 mzML 加 1 份 mzXML**。温州的正离子归档为 mzXML，额外覆盖该格式，未将其改名换扩展名。
- 仅用开发集正离子分析 MS1。通路轨从正确质子质量 `1.0072764665789`、峰强度严格大于 1000、ridge 求解、每窗 20 个 RBF 的 C++ 前端重建 `1,828 × 60`。经 `narrow` 第 30 轮和冻结的 1,659 窗并集掩码生成通路读出输入。全谱轨独立累计 8,192 个 0.5 Da 面积格，使用原来的两列强度特征，不使用 RT 列。
- 在单谱、5 份、10 份三种条件下调用同一个 `lung/release/`。参照从同院开发名单按固定随机序列取 20 轮，每轮排除自身，5 份沿用 10 份名单的前 5 个。只替换待查谱，参照谱、读出、标准差、方向、切点保持不变。两轨标准化后等权融合。
- 基准来源为 `reference_pair_20261226/vectors`、`path_ident_20261226/coded`、`pathway_coverage_20261226/measure` 与 `full7_v1/encoded/area.npy`。先核对摘要和顺序，仅用技术索引及特征列。未读取结局来调整处理方式。

| 开发来源 | 文件数与格式 | 原始读入约定 | 扫描证据的有效窗分母 |
|---|---|---|---:|
| 天津 MTBLS6990 | 2 份 mzML | Waters FUNCTION1。按原生分钟 float32 恢复再转秒，保留 8 位小数。声明 m/z 50–1,000 | 1,716 |
| 温州 ST003740 | 1 份 mzXML | 沿用原时间。无已核实量程，保持历史有效窗 | 1,828 |
| 北京 MTBLS12985 | 2 份 mzML | 沿用原时间。声明 m/z 70–1,050 | 1,710 |

### 5.2 从失败到复现

| 同一批开发谱的回放配置 | 最大 A0 绝对差 | 翻号次数 / 15 | 结论 |
|---|---:|---:|---|
| 默认构建，尚未恢复历史时间和量程 | 0.15650694 | 2 | 不通过。同一份北京开发谱在 5 和 10 份条件下翻号 |
| 恢复历史 Eigen 缓存参数 | 0.01968632 | 0 | 仍超差 |
| 再恢复天津原始时间精度 | 0.02202284 | 0 | RBF 已完全对齐，扫描证据的分母仍不一致 |
| 再恢复声明量程，历史编码器 | 1.027 × 10⁻⁸ | 0 | 通过 |
| 同样条件，公开源码开启兼容编译选项 | 1.027 × 10⁻⁸ | 0 | 通过，逐项差值与上一行相同 |

1. **矩阵乘法的分块会影响拟合**。本机默认的 Eigen 缓存设置与旧编码器不同。新增构建选项 `-DMASSLINKER_REPLAY_FIXED_CACHE=ON`，在拟合前设置软件提示值 49,152 / 3,145,728 / 37,748,736 字节，默认关闭。此开关没有修改系统缓存或已冻结的发布包。
2. **时间精度与量程各有独立作用**。逐一重核天津 3,494 个分析扫描的时间。恢复时间后 548,400/548,400 个 float32 RBF 参数一致。扫描证据 E 只在声明范围内完整覆盖的窗口上算分母。5/5 份量程掩码均与归档一致，未用本针检出的峰反推扫描范围。其他通路特征的掩码不随之改动。由此也能解释为什么仅修复 RBF 后最大偏差没有单调下降。
3. **容差范围**。方案未指定数值，本次开发比较函数要求两轨及 A0 最大绝对差小于 `2e-5` 且无翻号。公开源码复核另要求各项最大差小于 `1e-6`。实测 0.5 Da 面积、局部测量及位置、通路汇总 P、扫描证据 E 的差值均为 0，主嵌入 M 最大差 `2.9803e-8`。这里的通过仅指浮点容差内一致。

| 条件 | 比较数 | 最大 z_g 绝对差 | 最大 z_b 绝对差 | 最大 A0 绝对差 | 翻号 |
|---|---:|---:|---:|---:|---:|
| 单谱 | 5 | 2.0528 × 10⁻⁸ | 0 | 1.0264 × 10⁻⁸ | 0 |
| 5 份 | 5 | 2.0528 × 10⁻⁸ | 0 | 1.0264 × 10⁻⁸ | 0 |
| 10 份 | 5 | 2.0528 × 10⁻⁸ | 0 | 1.0264 × 10⁻⁸ | 0 |

## 6. 可复核材料与停步状态

### 本地封存

相对目录为 `reports/phase0_baseline_20261226/`。M4 两份原清单及其引用文件逐项复核通过，文件仍是只读。下面只列清单或汇总摘要，技术标识、原件、明细、论文内容和模型均留在本机。

| 相对路径 | SHA-256 |
|---|---|
| `m4_freeze_v1/lung/release/manifest.json` | `6c94533ffa86484e59148b010427c782164f43dce562ba3b97bae00b9226920e` |
| `m4_freeze_v1/release_qwen/manifest.json` | `97d11f3d2eb0dce671d99842e54be29ce01367b6c3eaf3afb14ed3468d838eb5` |
| `m5_intake_v1/intake/manifest.json` | `b73faff7de3cc880120e54d0e9791a36e51441ab4bd20a3579409b128f9c7547` |
| `m5_intake_v1/rag/release/denied.json` | `c87c00d92dabc8bbb7da186dd044d3954e34768b623de5253a5813ea896ea9a4` |
| `m5_intake_v1/rag/release/report.json` | `b4a25d63d0e5187025f1600ae967b63e265c6bb0ec3e192f0aebe5724961192d` |
| `m5_intake_v1/dev/lineage.json` | `e865ab1d2a6c1226f5daf4b4667104b6af24e55cd678f0f8767664eea10c81a7` |
| `m5_intake_v1/dev/historical_replay.json` | `bc65654ead18d65d00bd7894076dce67a7f629e7cfc55d3b55605c302628f640` |
| `m5_intake_v1/cpp/mirror_summary.json` | `c218803adbfa08aea8a3ee1d3f74f9db800bb838f5cdbac4de96b6886ceffa88` |

- `m5_intake_v1/catalog/audit.py` 生成登记核查结果，见 `catalog/summary.json` 和 `catalog/sources.json`。`technical.py`、`instruments.py`、`ebi_meta.py` 和 `seal.py` 负责技术键、文件头、候选目录与收据核对。`intake/manifest.json` 记录本次技术核验，**没有盲测特征文件摘要**。
- `m5_intake_v1/rag/audit.py` 生成追加排除策略与复核报告。用表中固定摘要作为 `open_guarded(root, policy_path, expected_sha256)` 的第三个参数，前两项分别为上述相对目录的根路径和 `denied.json` 的路径。不得用临时计算的摘要代替独立封存值。
- `m5_intake_v1/dev/` 下的 `stage.py`、`sidecar.py`、`exact.py`、`coverage.py`、`variant_embed.py` 和 `variant_replay.py` 用于开发回放。早期中间日志曾共用默认构建的编码器标识，历史各版本的实际二进制摘要以 `historical_replay.json` 中的 `source_exe_sha` 为准。公开源码复跑由 `cpp/same.py`、`cpp/check.py` 和 `cpp/mirror.py` 独立核对，输出见上表最后一行。

### 公开代码与测试

- [技术目录与有界头部核查](../../../masslinker_latent/fm/evaluation/blind_intake.py) · [合成 ZIP 测试](../../../tests/test_blind_intake.py)
- [开发回放校验](../../../masslinker_latent/fm/evaluation/dev_replay.py) · [编码器构建选项](../../../encoder/src/CMakeLists.txt) · [合成时间、量程和数值比较测试](../../../tests/test_dev_replay.py)
- [只读文献排除策略](../../../masslinker_latent/llm/rag_guard.py) · [合成目录测试](../../../tests/test_llm_rag_guard.py)
- 补齐既有 [spectrum_controls.py](../../../masslinker_latent/fm/evaluation/spectrum_controls.py) 源码，供 [冻结读出](../../../masslinker_latent/fm/evaluation/lung_release.py) 直接导入。沿用本地原实现，未改变模型或特征公式。

本轮相关的六个测试文件在独立代码副本中 **93 项通过**，兼容构建 CTest 极性回归 **1/1 通过**。全套测试还需本地 `assets/schema.json`、`safetensors` 和编译后的编码器。补齐测试环境后 **489 项通过，29 个子测试通过，1 项可选 Qwen3 运行时测试跳过**。全程使用 CPU，未加载外部研究做推理。

**本轮到此停止。** 恢复同一盲测候选的必要条件是取得与技术登记可核对的正离子液相原件、中心映射和可信的跨库人员去重依据，并重新核验入库资格。保持原预登记及封存状态，未启动 M5 第二步。
