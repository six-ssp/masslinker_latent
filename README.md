# MassLinker latent

从血清或血浆质谱学习代谢表征，用同一标本的跨测法复测、同一人的跨访视检索和跨研究癌症分类检验表征保留的信息。项目用于方法研究，未经临床验证。

**[MassLinker 2.0 的统一标尺](docs/reply-phase0-baseline-20261226.md)** · [基模结构](docs/fm-prototype-20261226.md) · [冻结读出结果](docs/fm-results-20261226.md) · [证据索引](docs/evidence-index-20261227.md) · [通路缺项与原句定位](docs/evidence-strict-20261227.md) · [文献用途限制](docs/evidence-scope-20261227.md)

**[条件流的补全与错配对照](docs/fm-guarded-20261227.md)** 模拟删窗误差下降 8.52%，跨极性预测对正确目标与错配目标的误差都降低。七研究纯 FM 的 AUC / ACC 为 0.5163 / 54.78%，独立噪声对照为 0.5162 / 54.78%。乳腺四队 AUC 0.4486。M2 未过线。

**[共享投影的通道拆分](docs/fm-channel-check-20261227.md)** 只投影面积与时间重心，角度组共同窗配对率从 66.02% 升到 75.59%，等宽分开投影仍为 66.02%。全研究检索 MRR 为 0.08716，低于直接使用两项的 0.10458。该复核不涉及疾病标签。

**[逐通路角度训练、四面复测与文献覆盖](docs/fm-angle-20261227.md)** 角度误差降幅约 85% 来自预测幅度缩小。3,204 个来源的跨极性检索 MRR 从 0.06297 升到 0.06667，但七研究纯 FM 的 AUC / ACC 只有 0.5129 / 54.05%，稳定双胜 0 / 7。乳腺四队 AUC 为 0.4482。M2 未过线。

**[投影约束与通路内方向核查](docs/fm-metric-20261227.md)** 同一批 721 对来源上，投影组末层配对率为 64.08%，差量组为 64.22%。保留末层相对权重、换回原测量方向为 80.44%，直接两项为 79.20%。这项四谱分析只用于定位信息损失。本轮未重评疾病分类。

**[固定余量训练与三组同折对照](docs/fm-margin-20261227.md)** 721 对来源中，余量组比方向组净多配对正确 26 对，比不加方向损失的差量组多 1 对。七研究纯 FM 的 AUC / ACC 为 0.5231 / 54.17%，原窗 ML 为 0.5509 / 55.12%。乳腺四队 AUC 为 0.4448。M2 未过线。

**[跨极性差向量训练与四面复核](docs/fm-direction-20261227.md)** 721 对验证来源中，方向组纠正 40 对，同时新增 65 个错误。七研究纯 FM 加权 AUC 从 0.5184 升至 0.5253，只有肾血清和天津肺上升，仍低于原窗 ML 的 0.5509。乳腺四队 AUC 为 0.4556。M2 未过线。

**[研究权重均衡对照与证据卡复核](docs/fm-balanced-20261227.md)** 仅调整辅助损失的研究权重，单卡训练 10 轮。七研究纯 FM 加权 AUC 从 0.5184 变为 0.5159，乳腺四队从 0.4384 变为 0.4327。七项稳定双胜 0 / 7，换曲线没有显著降低两端 AUC。M2 未过线，外部盲测继续封存。

**[同窗配对训练、差量与四面复核](docs/fm-differences-20261227.md)** 三组各 10 轮。固定位置下，隐藏差量组预测两谱差值的误差比零预测高 2.86%，上轮高 13.19%。七项纯 FM 最高 AUC / ACC 为 0.5255 / 54.55%，原窗 ML 为 0.5509 / 55.12%。M2 仍未过线。

**[三种实测窗恢复训练与同折复核](docs/fm-observation-20261227.md)** 三组各训练 10 轮，验证集均选中第 7 轮。最优传输组把人为遮挡的恢复误差降至 0.9893，直接回归为 0.9795。七研究纯 FM 的 AUC 为 0.5100–0.5135，原窗 ML 为 0.5509。5 张和 10 张轻参照没有带来稳定改善。M2 仍未通过，Qwen 微调和新盲测保持关闭。

**[通路归因对遮挡方式的敏感性](docs/evidence-fm-occlusion-20261227.md)** 同一张谱的冻结通路行分别清零或换为来源均值，七研究前五条平均重合 2.19 条，杭州 1.76 条。换掉同窗曲线后也可能反复入选。证据卡继续保留拒答标志。

MassLinker-FM 为每张谱输出 256 条具名通路，每条 128 维。[十轮训练及四面验收](docs/fm-ten-epochs-20261227.md)按预训练验证损失选中第 10 轮，七研究单谱加权 AUC 为 **0.5239**，ACC 为 **50.10%**，低于同条件原窗 ML 的 0.5509 / 55.12%。乳腺四队 AUC 为 0.4807。两端换曲线未同时显著掉点，基模未过线。新队列保持封存。

**[保留逐窗测量的联合读出](docs/fm-retained-20261227.md)** 七研究直接用面积和时间重心的 AUC 为 0.5595，拼上冻结通路向量为 0.5324。乳腺四队从 0.6249 降为 0.5378。两端换曲线未同时显著掉点，M2 未过线。

**[固定测量通道的四面比较](docs/fm-profile-channels-20261227.md)** 面积和时间重心直接接岭头，天津早批训练、晚批外推判对 42 / 59 张，原窗 ML 为 33 / 59 张。换成整项天津留出，AUC 从 0.7995 降为 0.5691。乳腺四队两项输入为 0.6249 / 65.23%。这些是固定输入对照，七研究仍无稳定双胜。

**[加入局部对照的十轮训练](docs/fm-local-profiles-20261227.md)** 七研究 AUC / ACC 为 0.5112 / 53.94%，杭州 0.4918 / 47.92%，乳腺 0.4215 / 42.82%。M2 仍未通过。[共同窗同源匹配](docs/fm-pair-match-20261227.md)中，完整通路成员为 74.76%，第一层投影后 66.57%，末层 63.11%。这组匹配率用于检查曲线保留，不能当作疾病分类成绩。

**[同一读出头的四面输入核查](docs/fm-input-controls-20261227.md)** 七研究仅凭窗口可见位即可达到 0.5616 / 53.77%。天津晚批的可见位 AUC 为 0.6830，乳腺为 0.3940。可见模式能影响预测，来源可能包括采集条件。[同窗数压力测试](docs/fm-mask-stress-20261227.md)分开比较了实际低覆盖谱、两种模拟缺失及扣除背景后的曲线关系。

**[共同窗曲线约束与四面复评](docs/fm-common-20261227.md)** 从相同初始权重训练十轮。共同窗与[上一版相似度目标](docs/fm-geometry-ten-20261227.md)均按预训练验证损失选中第 7 轮。七研究加权 AUC 从 0.5123 升到 0.5228，ACC 从 53.91% 升到 54.83%，仍低于原窗 ML。限窗时 26 项研究都能观察到真实曲线相对清零的偏相关增益，但新目标只在 5 项中超过上一版。乳腺、轻参照和双端换曲线也未过线。

**[逐窗模型](docs/fm-member-encoder-20261227.md)** 在[暂缓 484 张测法或质量待查采集](docs/fm-assay-qc-20261227.md)后，用 46,952 张谱训练，固定 14,336 张谱验证。在其中 26 项研究、3,204 个登记来源的跨极性检索中，[冻结状态投影重训](docs/fm-state-retrain-20261227.md)的平均倒数排名为 0.07808，低于同设置随机初始 0.08812 和直接逐窗两项 0.12807。存在[运行顺序混杂](docs/fm-members-order-20261227.md)。后续疾病分类见[逐窗五项输入](docs/fm-five-profiles-20261227.md)和上述两版十轮对照。

[原生矩辅助训练](docs/fm-native-auxiliary-20261227.md) · [真实跨极性配对](docs/fm-pairing-20261227.md) · [共享窗口与重建](docs/fm-window-removal-20261227.md) · [静态路由与生理属性](docs/fm-pathway-prior-20261227.md) · [证据卡稳定性](docs/evidence-stability-20261227.md)

[旧分支阶段总结](docs/progress.md)记录了同一批 693 份标本上 `gate` 的 0.6737 / 65.54%。这组成绩属于带专门校准的历史分类器。新基模采用冻结表征与统一读出头。

## 代码入口

| 路径 | 用途 |
|---|---|
| [encoder/src](encoder/src) | C++17 编码器。用径向基函数拟合信号窗口，输出权重、中心和宽度 |
| [masslinker_latent](masslinker_latent) | 数据准备、通路编码器、自监督训练、读出与语言模块 |
| [scripts](scripts) | 基线评估、表征探针与信号诊断 |
| [tests](tests) | 单元测试与集成测试 |

## 最小验证

建议在独立 Python 环境运行。核心示例只用 CPU 和合成输入。

```bash
python -m pip install -e '.[test]'
python -m masslinker_latent --help
CUDA_VISIBLE_DEVICES='' python -m pytest -q tests/test_model.py tests/test_data.py tests/test_training.py tests/test_language.py
```

编译质谱编码器需要 CMake 3.16 或以上、C++17、Eigen3 和 zlib。

```bash
cmake -S encoder/src -B encoder/build -DCMAKE_BUILD_TYPE=Release
cmake --build encoder/build
MASSLINKER_ENCODER="$PWD/encoder/build/msi_linker" CUDA_VISIBLE_DEVICES='' python -m pytest -q -rs
```

编码器集成测试会在临时目录生成合成输入。缺少项目原始映射表时，测试套件会跳过一项可选的映射规模核验。

## 使用自己的数据

按各子命令的 `--help` 指定路径。输入文件和训练配置由使用者在本地准备。

1. 用 `schema --pathways … --compounds … --output …` 建立窗口与通路映射。两张表的必需列分别为 `kegg_id, compound_names` 和 `id, mz_min, mz_max`。候选映射不能直接确认化合物身份。
2. `encode` 需要本地 `--encoder-data` 目录和上一步的 `--schema`。可参考[合成编码测试](tests/test_encode.py)了解输入格式。阈值诊断脚本另支持 `--compounds` 和 `--encoded-root`。
3. `prepare` 读取的清单应包含 `sample_id, study_id, subject_id, polarity, encoded_path, label, split`。同一人的多份谱放进同一组。跨研究评估时留出整项研究，只用来源研究选择模型和阈值。
4. `train` 和 `train-language` 均通过 `--config` 指定本地配置。可参考[训练测试](tests/test_training.py)了解最小用法。

- [通路模型](masslinker_latent/model.py)与[训练代码](masslinker_latent/train.py)对应基础流程。
- [拟合位置与曲线对比](masslinker_latent/observed_contrast.py)提供保留已拟合位置的窗内数值交换及对比损失，可单独在合成数据上验证。
- [传统分类基线](scripts/baseline_controls.py)和[线性探针](scripts/probe_layers.py)用于检查表征质量。在同一份测试名单上比较排序能力和准确率。

当前版本维护源码、测试和汇总报告。原始谱、通路映射、样本清单、逐例结果、运行配置和模型权重留在本地。公开测试验证基础流程，复现报告里的研究数值还需要相应的研究数据和本地实验流程。
