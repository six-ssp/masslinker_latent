# M5 外部盲测候选重选｜公开登记、原件前缀与独立性

2026-12-27 · 按 [执行单](../plans/plan-m5-candidate-search-20261227.md)（`779eb60`）复核，衔接 [上次入库核查](reply-m5-intake-20261227.md)。

**结果只有 1 项值得提交预登记审议，无法列满 3–5 项。** 西班牙肺癌血清研究 **MSV000092213** 的 3 份正离子原件前缀全部通过本机解析验证，未发现与已用登记、已知关联文献或主要机构的交集。它有健康对照和手术前后重复访视。公开资料未能在不接触分组的条件下证实独立人数达到 40。按肺癌方向“尽可能 ≥40”保留为有条件候选。若要求事前确认至少 40 名独立受试者，本轮 **0 项**满足。胰腺癌和肾癌均无可直接推荐的独立队列。

**本轮没有预登记、整谱入库或预测。** 仅使用 CPU，未读样本结局表、未按结局分组、未提取特征、未改动 M4/M5 封存包和文献排除清单。以下的“通过”均限定在抽检对象和核验范围内。

## 1. 预登记审议对象

| 项目 | MSV000092213 的证据与边界 |
|---|---|
| 登记与任务 | [MassIVE 登记](https://massive.ucsd.edu/ProteoSAFe/QueryMSV?id=MSV000092213) · [PROXI 记录](https://massive.ucsd.edu/ProteoSAFe/proxi/v0.1/datasets/MSV000092213)。人肺癌血清，有健康志愿者对照。没有把良性结节鉴别列为该研究已具备的任务 |
| 研究设计 | [原文方法](https://pmc.ncbi.nlm.nih.gov/articles/PMC10629266/)支持非靶向 UHPLC，C18 与 HILIC，ESI。包含术前和术后访视。若后续审定，需事前固定基线访视、主色谱方法和同人去重规则 |
| 仪器分层证据 | 方法与登记对应 Agilent 1290 UHPLC、6550 iFunnel Q-TOF。三份前缀均实测 Agilent 文件类型、ESI、四极杆飞行时间分析器、正离子和 MS1。具体仪器型号、色谱柱及每针所属方法不能仅凭上述文件头确认 |
| [原件目录](https://massive.ucsd.edu/ProteoSAFe/dataset_files.jsp?task=13012fcb3fae4b12beeff99aa59941af) | raw 目录共 444 个 mzData XML，222 个路径标记 POSITIVE。其余条目不据目录惯例推断极性。444 个文件名与大小组合唯一，仅 396 个不同文件名。未按名称推断身份 |
| 预计合格人数 | **未核实**。库内总文件数、正离子路径数和多色谱重复都不能替代人数。未加总分组人数，未读样本对应表。不能确认能组成同中心同批、排除自身的 10 份参照 |
| 本机可读性 | 原读入器只接受 mzML / mzXML。本轮新增受限的 mzData 1.05 前缀适配。3/3 个文件可无数值损失地转给现有 C++ 解析器。未验证完整文件末尾、所有针或跨方法兼容性 |
| 登记与机构 | 研究号、已知项目标识、PMID 和 DOI 未命中排除集。DataCite 声明机构为 University of Huelva。关联医院和作者机构词复核见第 3 节 |
| 预先排除文献 | [数据 DOI 10.25345/C5BN9XD04](https://doi.org/10.25345/C5BN9XD04) · [PMID 37843028](https://pubmed.ncbi.nlm.nih.gov/37843028/) · [论文 DOI 10.1021/acs.jproteome.3c00356](https://doi.org/10.1021/acs.jproteome.3c00356)。同时加入 `MSV000092213` 与 `PMC10629266` |
| 对接范围 | 若获批，可评估冻结三肺 Rule A0 的适用性。本轮没有验证该模型在此队列上的效果，也未把任一方法指定为最终主轨 |

### 前缀实测

1. 在官方技术目录中仅选择 `raw`、正离子路径、XML 扩展名，排除 QC、blank、pool 和标准混合物标记。按固定字符串 `20261227:` 与技术路径拼接后的 SHA-256 排序，取前三个不同条目。没有按任一临床字段选取。
2. 通过 [GNPS2 公共链接服务](https://wang-bioinformatics-lab.github.io/GNPS2_Documentation/api/) 定位 MassIVE 原件。服务器曾限流，等待后沿用原名单。实际成功响应为 HTTP 200，未返回局部范围，客户端流式只读前 **131,072 字节**即关闭。三份合计 **393,216 字节**，三份前缀摘要不同。仅按归档的总大小核定上限，HTTP 200 本身不证明范围服务可用。未取得完整文件，不能声称已核对整谱校验和。
3. 从前缀中只处理已闭合的扫描，丢弃末尾不完整片段。共核对 **35 个完整扫描**。检查 mzData 版本、正离子、`msLevel=1`、`Scan`、时间单位、数组长度和字节序。只把扫描时间与二进制数组写入临时解析测试输入，不转发样本名或原始路径。
4. 以项目原有 [C++ 读入器](../../../encoder/src/mzxml_parser.cpp) 逐一扫描比较。秒制保留时间、64 位 m/z、32 位强度精确提升到 double 后，**35/35 个扫描的长度和全部值逐位一致**。未调用 RBF、分箱、分类或语言模型。原件声明 `PeakDetectedSpectrum`，只能说明已存峰序列在转换中无损，不能恢复采集端未保留的 profile 信息。

## 2. 三库检索口径

### 首轮检索

| 入口 | 实际检索范围 | 进一步核实 |
|---|---|---|
| [MetaboLights / EBI Search](https://www.ebi.ac.uk/ebisearch/ws/rest/metabolights) | 11 组器官、癌种及血液词，共 1,110 个唯一返回标识。排除 88 个化合物标识后有 1,022 项研究，65 项命中既用登记，余 957 项 | 107 项同时命中肿瘤与血液词。核对 39 项调查表技术字段、24 项官方原件目录 |
| [Metabolomics Workbench](https://www.metabolomicsworkbench.org/rest/study/study_id/ST/summary) | 4,821 行摘要，去重 4,820 项。结合来源、物种与分析技术宽筛 552 项，去掉 57 项后核对 495 项研究级资料 | 75 项直接关键词命中，另扫 420 项以防漏掉非癌标题。494 项有研究摘要，1 项仅有标题。26 项器官与肿瘤宽词共现，20 项命中明确词 |
| [MassIVE](https://massive.ucsd.edu/ProteoSAFe/datasets_json.jsp) | 20,918 项登记，器官或泛癌词 690 项，叠加肿瘤词 280 项。41 项匹配血液介质，补查 28 项代谢、脂质等相关记录 | 69 项中直接剔除 2 个历史 MSV 号，余 67 项继续查关联、格式和研究设计。逐项核对 15 个原生目录 |

三库命中范围不同，存在镜像和重复版本，不能直接相加。目录技术计数包含多方法、复测和可能的质控针。提前因研究设计、材料、既往使用或机构冲突退出的对象不再获取原件。对未确认的项目不以登记描述替代物理证据。早期还对 MSV000088324 和韩国登记做过链接与范围请求探测，未取得可解析的正离子前缀，不计入成功样本。

### 扩大检索后的复核

2026-12-27 拉取至 `3470d3c` 后，指定的候选执行单没有变化。本次继续限定在候选筛查。**未增加符合条件的独立研究。** 下表中的条数是研究级检索覆盖，不代表合格受试者人数。

| 来源 | 补查方式 | 结果 |
|---|---|---|
| MetaboLights | 加入泛癌、血液诊断筛查及人血非靶向代谢组 3 组检索词 | 14 组共 1,712 个去重研究号，排除 100 个已用号后余 1,612 项。较首轮增加 690 项，其中 35 项已用，净增 655 项。复核 35 项宽词命中和 14 项标题含糊的技术描述，未发现新增符合者 |
| Workbench | 暂时取消 LC-MS 平台限制，补查未注明来源、其他材料、血液同义词和混合平台 | 170 项宽筛，复核 72 份研究级说明和 28 份分析记录。15 项同时出现目标器官和肿瘤词，其中 11 项 GC-MS、2 项 NMR、2 项直接进样 |
| MassIVE | 不强制在标题或摘要中出现器官名，补查泛癌、液体活检、代谢和脂质等表述。另用器官别名复查 | 血液与代谢词交集 527 项，较首轮 69 项宽筛新增覆盖 512 项。其内泛肿瘤词命中 44 项，复核新增的 29 项。器官别名与代谢词另命中 253 项。两条路线去重并应用排除表后，新增自动筛查范围共 670 项，不能把重叠计数相加 |

- Workbench 复拉后首轮 495 个保留登记号无增删。发现 ST002097 同时有人和小鼠两条登记，现按“保留人类记录后去重”核对。该研究取材为肝，不改变 72 项复核清单。扩检中的 [ST003989](https://www.metabolomicsworkbench.org/rest/study/study_id/ST003989/analysis) 与 [ST004177](https://www.metabolomicsworkbench.org/rest/study/study_id/ST004177/analysis) 虽标记正离子 ESI，但色谱字段是 GC，已计入上述 11 项。[ST001269](https://www.metabolomicsworkbench.org/rest/study/study_id/ST001269/analysis) 为正离子 Orbitrap 直接进样。
- [MSV000093118](https://doi.org/10.25345/C5GM8202W) 的[相关论文 PMID 38253803](https://doi.org/10.1038/s43018-023-00697-7)涉及可切除胰腺癌术前血浆。没有核实到健康或良性对照设计。[MTBLS13787](https://www.ebi.ac.uk/metabolights/MTBLS13787) 中的质控样本不作为临床对照。
- 对唯一待审对象 MSV000092213，重新请求官方目录，**444/444 个原件的路径和字节数与先前一致**。PROXI 的登记号、物种、仪器、论文、摘要和数据链接与上轮一致。重新确定的 3 个抽检位置与原收据逐一匹配，复核前缀 SHA-256 后用重新编译的读入器离线回放，3/3 份、35/35 个完整扫描仍然逐值一致。没有重复下载或把同一批抽检计成 6 份。目录相同不能证明远端完整文件逐字节不变。

## 3. 独立性与文献泄漏

- 用本地 154 项历史登记加上 7 个主研究、杭州和乳腺 4 队列，按登记号实际去重为 159 项。再排除 `ST001937` 和 `ST002498`。另查既有盲测名单和早期项目目录。只查登记、脚本、目录存在性与技术收据。
- 对 159 项逐一核对登记和 [Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=ACCESSION_ID%3AMSV000092213&format=json&resultType=lite) 的登记号关联。55 个既用 Workbench 研究均有项目号。并入库方、论文与历史补充信息后，124 项有 PMID，148 项有 DOI，126 项有结构化机构字段。未披露的项目关系无法据此排除。共同引用同一文章也可能来自二次汇编，本轮按严格口径先排除。
- 核对 Huelva、Juan Ramón Jiménez、Virgen del Rocío、Seville / Sevilla、Navarra、Jiménez Díaz、CIBERES 等名称和别名。登记和现有研究级文字未发现明显交集。另在扩展排除集的 163 个 PMID 上按作者单位定向复核，无命中，候选论文自身能被同一检索命中。**这不能证明受试者身份或全部招募中心无重叠。**
- **RAG 风险确实存在。** 只读文献索引中精确命中该 PMID 与论文 DOI 共 1 条，原排除表未显式列出。对既有 3,970 张开发证据卡及 794 条脱敏模型输入仅做标识字面匹配，均为 0 命中。未运行盲测推理或检索增强生成。此检查无法排除未标引转述或底座模型预训练时接触过公开论文。若批准预登记，需先追加上表文献和别名，独立封存并复核排除效果。本轮未写入原清单。

## 4. 重要排除项和证据缺口

下表用于避免重复筛查，**不构成候选排名**。未入围项目没有通过完整前缀验收。

| 登记 | 方向和证据 | 排除或暂缓理由 |
|---|---|---|
| [MSV000088324](https://massive.ucsd.edu/ProteoSAFe/QueryMSV?id=MSV000088324) | 肺，668 个 mzML、668 个 RAW，[数据 DOI](https://doi.org/10.25345/C5VG37) | 与已用 MSV000087756 同属北京大学相关机构，登记联系人信息也有直接交集 |
| [ST001231](https://www.metabolomicsworkbench.org/rest/study/study_id/ST001231/analysis) | 主研究为肺结核，研究设计涉及肺癌和正常对照。PR000824，反相 Q Exactive ESI，318 个 RAW。[数据 DOI](https://doi.org/10.21228/M85Q5K) | [PMID 35461097](https://doi.org/10.1016/j.envint.2022.107240) 同时关联 ST001430、MTBLS136、MTBLS204、MTBLS205。只证明文献交集。无法确认肺癌子任务独立规模及本机 RAW 转换 |
| [MTBLS13150](https://www.ebi.ac.uk/metabolights/MTBLS13150) | 肺癌免疫治疗，134 个 ZIP，[PMID 42291216](https://doi.org/10.1016/j.isci.2026.116124) | 未证实合适的健康或良性对照。主要作者单位与 MTBLS850、MTBLS2746、MTBLS13538 有重叠 |
| [MTBLS15406](https://www.ebi.ac.uk/metabolights/MTBLS15406)、[ST000388](https://www.metabolomicsworkbench.org/rest/study/study_id/ST000388/summary)、[ST002773](https://www.metabolomicsworkbench.org/rest/study/study_id/ST002773/summary) | 肺，均有本地历史处理记录 | 分别找到归档编码、全量编码和双视图处理目录。ST002773 另与 ST003632 同属 Emory，且 [PMID 40137139](https://doi.org/10.3390/metabo15030174) 命中已退回研究的关联排除项 |
| [ST004818](https://www.metabolomicsworkbench.org/rest/study/study_id/ST004818/summary)、[ST003950](https://www.metabolomicsworkbench.org/data/DRCCMetadata.php?StudyID=ST003950) | 肺，目录分别有 84 和 78 个 mzML | 前者为全血，后者为 MRM 靶向采集 |
| [MSV000099311](https://massive.ucsd.edu/ProteoSAFe/QueryMSV?id=MSV000099311) | 胰，血浆，155 个 mzML，[PMID 41813352](https://doi.org/10.1016/j.aca.2026.345225) | 维也纳大学与 ST003137、ST003138 重叠，另与已用[捷克研究](https://doi.org/10.1038/s43856-026-01445-5)存在作者单位交集 |
| [MSV000100574](https://doi.org/10.25345/C5BV7B84J) 和 [MSV000100560](https://doi.org/10.25345/C5599ZF8V) | 胰，KIST，Q Exactive。504/504 份 RAW 文件名与大小的组合相同 | 按同批疑似镜像处理。未证实所需血液介质、健康或良性对照和关联论文。探索性的链接请求受限流，未取得可核验的成功前缀 |
| [MTBLS7260](https://www.ebi.ac.uk/metabolights/MTBLS7260) | 胰，PLCO 风险研究，4,140 个 .d.zip，[PMID 38175578](https://doi.org/10.1093/clinchem/hvad186) | MD Anderson 与 MTBLS8764、ST002235 有机构交集，且未验证 .d 离线读取 |
| [ST004066](https://www.metabolomicsworkbench.org/rest/study/study_id/ST004066/summary) | 胰，血浆，460 个 mzXML，[PR002553](https://doi.org/10.21228/M8NC2B) | 已有编码和历史辅助训练记录，虽不在 159 项内，也不具备首次接触条件 |
| [MTBLS3838](https://www.ebi.ac.uk/metabolights/MTBLS3838) | 肾，负离子，[PMID 36484409](https://doi.org/10.1021/acs.jproteome.2c00293) | 与已用 MTBLS1839 同论文且机构重叠 |
| [MTBLS12539](https://www.ebi.ac.uk/metabolights/MTBLS12539) | 肾，38 个 mzML，交替极性，[PMID 41067230](https://doi.org/10.1016/j.xcrm.2025.102410) | 人与动物材料混合登记，未证明非靶向、独立人血样规模和符合协议的正离子采集 |

其余近似命中还包括 [MSV000082883](https://doi.org/10.1002/cam4.1107) 的血清蛋白质组、[MTBLS13787](https://doi.org/10.1186/s12866-026-05171-9) 的直肠癌恶病质研究及仅有文本数据的 [ST001018](https://www.metabolomicsworkbench.org/rest/study/study_id/ST001018/files)，均未纳入。

## 5. MTBLS14248 的 Linux 工具链

**当前账户没有证据能离线、无损地将该批 WIFF 直接读为正离子 MS1。** 沿用 [上次技术目录回执](reply-m5-intake-20261227.md) 核实的 28 份血清、正负各 28 针、56 个压缩包内均有成对的 `.wiff` 和 `.wiff.scan`。本轮未重新请求其原件。重新核对 [EBI 文件索引](https://www.ebi.ac.uk/metabolights/ws/studies/MTBLS14248/public-data-files?file_match=true&folder_match=true) 仍只有 56 个 WIFF 压缩包。系统 Python、项目虚拟环境和命令路径的重复检查没有发现新增可用工具。

- 项目读取器接受 mzML 与 mzXML。检查可执行路径、项目、用户本地软件目录、系统 Python 和项目虚拟环境，未找到可用的 SCIEX 读入器、已配置的 msconvert / Wine 链或 OpenSXRaw。存在 Docker 命令，但当前账户无权访问 Docker 服务，无法据此确认镜像可用。
- [ProteoWizard 官方说明](https://www.proteowizard.org/download.html)列出的原生 Linux 厂商支持范围不包含该 SCIEX 路径。[OpenSXRaw 说明](https://github.com/Sigilweaver/OpenSXRaw)对 TripleTOF 系列列有质量校准限制。即使另装工具，也需用独立参照验证数值对应。本轮没有安装转换器或把可打开容器视作无损验证。

## 6. 复核入口与封存状态

- [检索与登记交叉检查](../../../masslinker_latent/fm/evaluation/candidate_search.py) 包含首轮 11 条和补充 3 条 EBI 检索式、Workbench 血液研究宽筛、MassIVE 补充筛查、技术目录、文献关联和三文件选择。命令行只更新公开研究索引计数，不自动下载原件。研究级检索命中仍需核实材料和任务设计。
- [mzData 有界验证](../../../masslinker_latent/fm/evaluation/mzdata_prefix.py) 与 [C++ 逐值检查](../../../tests/check_mzdata_prefix.cpp) 只覆盖所见的 XML 方言。不能直接当作完整队列转换器。[合成测试](../../../tests/test_candidate_search.py) 覆盖错误极性、MS 层级、阵列精度、截断、下载上限、目录重复和排除条件等。四个相关测试文件合计 **55 项通过**，其中包含实际编译的 C++ 读取器合成回归。
- 私有回执根目录为 `reports/phase0_baseline_20261226/m5_candidates_v1/`。按本次缓存重放了 11 组查询的登记去重、495 项 Workbench 清单、MassIVE 宽筛、三份头部选择及数值比较。历史登记排除用 `audit/registry.py`、`xref.py`、`org.py` 与 `terms.py`，主核验为 `audit/audit.py`。文献标识匹配见 `audit/literature.json`。旧训练接触仅查本地 `data/audit/` 下以研究号开头的历史目录和 `reports/deletion_adapted_latent_20261205/plasma_bridge.py` 的使用约定。
- 增量检查支持用 `python -m masslinker_latent.fm.evaluation.candidate_search --expanded "$LEDGER"` 刷新元数据计数，其中参数应指向私有登记表。`replay_mzdata_prefixes` 离线核对已选条目、长度、前缀摘要和读入结果，拒绝错位、重复或不完整的三份前缀。增量收据位于同一根目录下的 `review/` 和三库各自的 `recheck/` 子目录。

在有 C++17、zlib 开发文件和项目 Python 环境的工作副本中，可仅用合成数据执行以下回归。

```bash
work=$(mktemp -d)
c++ -std=c++17 -O2 -Iencoder/src tests/check_mzdata_prefix.cpp \
    encoder/src/mzxml_parser.cpp -lz -o "$work/compare"
MS1_PREFIX_READER="$work/compare" CUDA_VISIBLE_DEVICES="" python -m pytest -q \
    tests/test_candidate_search.py tests/test_blind_intake.py \
    tests/test_dev_replay.py tests/test_llm_rag_guard.py
```

本机 zlib 使用用户目录已安装的头文件和静态库，未改动项目构建或系统软件。以下为收据摘要，不包含原件或逐例内容。

| 私有相对路径 | SHA-256 |
|---|---|
| `lights/receipt.json` | `6126f571069fc44f20dc8dce92c388bf38ec2851573fbc898572bd2c6c7a6df0` |
| `mw/receipt.json` | `96c5584aac17232fdb8801af612f6a35f8d9e23d39e7bc67012a8c1d0b5a9160` |
| `massive/screen.json` | `43014fbc686db3e7328d8765d29b1b9ca066ef3e6a70108777216ae3ce144877` |
| `audit/receipt.json` | `43e54fb522632949888b003dfc1e0673292b136c133a92c46dc1d8d420742b4c` |
| `audit/literature.json` | `37d788b486a992e9c4f45bb677ede6138221b158e24ac633747904f4580a6733` |
| `audit/lexical.json` | `375c0d050c6ce0965024b6893a442d16973f01875628abc5cdd44537a1467d60` |
| `lights/recheck/counts.json` | `f0de7f62c667bb3330aada1a86239b982a4374dec30c21f1cc59727592b55790` |
| `mw/recheck/extended.json` | `07165ec947818f25be6dce8df1ad3bce641b8789869df80503a835d748513dba` |
| `mw/recheck/analysis.json` | `16ebd446900677e733692006bb60a6cee69f9c487ab13aa6e97c5eea94005498` |
| `massive/recheck/counts.json` | `a0f66e32fdd2d0d28ad26f4f7cda1207f1c3a15d6ffc56971c170e35fcee239d` |
| `review/review.json` | `f6f13b69ba7f35b410e457cd02ae1b8db98321ecaa48266be13489ff2d725389` |

与 [M5 上轮清单](reply-m5-intake-20261227.md) 核对，三肺发布清单 `6c94533f…`、统一 LoRA 清单 `97d11f3d…`、入库收据 `b73faff7…`、只读文献追加策略 `c87c00d9…` 均保持不变。**停在候选审议，不进入正式预登记和拆封。**
