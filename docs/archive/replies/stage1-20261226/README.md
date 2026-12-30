# 阶段一汇总表与复现索引

[返回报告](../reply-stage1-closeout-20261226.md) · [执行计划](../../plans/plan-p0-closeout-20261226.md)

公开文件只含汇总指标、研究号、方法标记与合成 JSON。标本、逐例分数、标注、缓存、模型参数和完整训练记录均未上传。下列本地路径供有实验归档的协作者复核，公开仓库不含这些归档。

## 表格怎么读

- [means](means.csv) 给出各条件的 AUC、ACC 和绝对区间。[paired](paired.csv) 记录 model 减 ref 的差值和配对区间。CSV 的 ACC 与差值用比例，报告中换算为百分比或百分点。每项研究等权平均五份名单，seven 先按 693 份的研究规模加权，不含杭州。paired 的 seven 行 wins 是五次加权结果中的双胜数。
- [rosters](rosters.csv) 保存每研究、每名单的汇总，含五套名单下重复使用的同一批留出谱。[wins](wins.csv) 的 seven 行 wins 统计 35 次研究×名单比较，stable 统计七项中五名单全胜的研究数。[baselines](baselines.csv) 含 12 套对照和 cross。逐指标上界取 original、common、scan、ml_direct、ml_peer、ml_conditional、ml_scaled、ml_area_seen、ml_seen、ml_area、ml_four、ml_root 的最大值。并未把这个上界当作可部署方法。
- [inner-summary](inner-summary.csv) 汇总 A 最先封存五组内折回放，positions 是重复验证行数。real 是独立重训的纯 P，swap0 至 swap2 为训练错配。swaps 与 swap_mean 同义，按指标求均值。both15 表示三轮置换乘五名单的双胜次数。cover 首先比较覆盖率，cover_count 按执行单显式计数。probe 在旧 P+E 联合头里关闭 E。pe 为原 P+E，gate 为受保护的完整组合。real_full、real_zero、real_robust 为参照或来源阈值诊断。
- static、epoch0、allvalid、high 分别对应静态路由、第 0 轮、全有效窗和高强共同窗。无前缀为重训纯 P，pe_ 是联合读头，gate_ 用新内折分数重新校准。例外为 pe_swap0 与 gate_swap0，两者只试一次，后者固定既有附加分量，不用于主判定。x_ 是原头迁移，C 中按改动后的训练来源更新参照资格。两种情况下测试标本身份与顺序始终锁定。
- [masks](masks.csv)、[neighbors](neighbors.csv)、[recode](recode.csv) 记录掩码、重建主来源参照后的每通路邻居和 1,100 重编码。另有[完全冻结原来源支持的干预](fixed-c.csv)及[拆分成员与近邻](pdac-roles.csv)。这两表中 dauc、dacc 与上下界均相对原输入计算，p 指原联合头关 E。high_only_E 只去掉 E 的弱档，high1100_P 用新 W/C/B 替换 P。后者在这张附表仅覆盖胰腺癌，七项统一口径见 means。
- [qc-design](qc-design.csv) 给出可用量及不能做的档位。[qc](qc.csv) 给出 20 次抽样的均值、样本标准差、相对原判定翻转率 flip、两次随机抽样的翻判率 pair_flip 和至少翻转一次的占比 ever_flip。fixed 的 size=0 表示历史参照。controls 是登记对照，mixed 不使用标签，early 只用早批。common4 为天津、温州、捷克和肾血清。alpha025 仅用于杭州诊断。
- [缓存核验](availability.csv)和[指纹交叉](overlap.csv)区分可读取、正面积与临床重合。[属性覆盖](attributes.csv)、[多谱计数](views.csv)、[研究内变化](varying.csv)按原分层监督协议核查。attributes 的 deposit 是登记样本数，origin 是来源名统计，均不能等同独立人数。[前作登记号](previous.csv)的空白表示对应口径无记录。
- [合成卡 1](synthetic-1.json)和[合成卡 2](synthetic-2.json)演示方向和拒答，不能用于模型性能评价。

## 本地复现顺序与证据路径

以下 D 表示 `reports/path_ptrain_20261226/`，R 表示 `reports/`，A 表示 `data/audit/`。文件对以实验归档为准。全部使用本地 CPU，BLAS 和 PyTorch 每进程单线程，未取用 GPU。

| 环节 | 代码、配置 | 输出与核对记录 |
|---|---|---|
| 原始模型与名单 | R/path_transfer_20261226/heads_t.py、R/path_fusion_20261226/oof_f.py、R/path_ident_20261226/panel_i.py、R/rank_transfer_20261226/splits.json | R/path_transfer_20261226/validated/control、R/path_fusion_20261226/features、protected |
| A 输入 | D/约定.md、prepare.py、masslinker_latent/within_window.py（项目根）、D/cover/build.py、D/inputs_p.py | D/swapped/manifest.json、split/crosscheck.json、cover/verified.json、panel.json |
| A 训练与半参照 | D/train_p.py、freeze_p.py、first.py、replay/replay_a.py、replay/check_a.py、counts_p.py | D/heads、a_frozen、replay/summary.csv、replay/verified.json、counts/manifest.json |
| B、C 重训与融合 | D/variants.py、extend_p.py、outer_bc.py、recal/gate_recal.py、supplement.py | D/extend、score_static、score_epoch0、score_allvalid、score_high、recal/replay.json。各方向记录选步、阈值和回放误差 |
| C 掩码与阈值 | R/window_censor_transfer_20261205/共同质量范围约定.md、R/common_pathway_20261226/limits/核验.md、D/pdac/{masks,eight,recode,strict,score_eight}.py | D/pdac/八项核查.md、recode/results.json、strict_counts.csv、high_metrics.csv、new_neighbors.csv、D/{high,allvalid}.json |
| 分数与区间 | D/collect.py、score_p.py、validate_all.py、check/independent.py、package_final.py | D/extended/sealed/manifest.json、tables2/{means,delta,rosters}.csv、extended/check/verified/。独立按秩、阈值核对 360 项均值，另核对 520 行历史对照 |
| 大库输入 | A/acquisition_full_inputs_20261031_v1/inputs/rows.json、D/cache/{audit_cache,summarize,overlap}.py、R/pathway_coverage_20261226/measure/pathpool.py | D/cache/{summary,timing,overlap}.json、R/path_repeat_20261226/blind/excluded.json |
| 大库计算 | D/fm/build.py 初算，final.py 用正面积过滤重算，review_clean.py 复查 | D/fm/{results,filtered,checked-filtered}.json。仅 filtered/ 为正式计算分片，按分片 i 字段还原 train 后接 val 的清单顺序 |
| 生理字段 | D/attributes/{audit,reconcile}.py、masslinker_latent/typed_demographics_v1.py、A/sample_grouped_text_20261103_v2 | D/attributes/{verification,replayed}.json、核验.md |
| 前作与联网 | D/prior/audit_prior.py、A/MTBLS3838_paired_serum_20261124_v1/audit_results.json、A/spectral_language_common_20261129_v1/local_MTBLS12058_6039_polarity_qa_20261130/manifest.json | D/prior/{verified.json,summary.csv}、D/network.tsv |
| 证据卡 | D/card/generate.py | D/card/timing.json、证据卡核验.md、private/ 与 public/ 分开 |
| 轻 QC | D/qc/{freeze_qc,assess_qc}.py、R/path_readout_20261226/complete_fit、routing/coefficients.csv | D/qc/{sampling.csv,metrics.csv,verified.json,方案.md} |
