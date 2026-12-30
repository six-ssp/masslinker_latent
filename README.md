# MassLinker 2.0

**从单针 LC–MS 全谱到可核验的中文研究说明。** 质谱模型提取样本特征，独立读出层完成定量，程序绑定证据与文献。Qwen3 根据锁定的证据写作，核验失败时保留原文并转人工复核。

[GitHub Pages 工作台](https://six-ssp.github.io/masslinker_latent/) · [下载离线首页](https://raw.githubusercontent.com/six-ssp/masslinker_latent/main/docs/index.html) · [终版汇报](docs/report-final-briefing-20261230.md) · [研究档案](docs/archive/README.md)

浏览器打开 `docs/index.html` 即可离线回放。六份展示谱均为合成示范，使用真实推理原文。默认例展示双轨和前两条通路同向的阳性信号，第四例展示数值错误被拦截。研究边界分没有患病概率含义，本项目仅供研究与复核。

## 三个独立环节

| 环节 | 输入和方法 | 输出与边界 |
|---|---|---|
| 表征 | MS1 线性面积按 0.5 Da 汇入 8,192 格，不使用保留时间。冻结 T2-v2.2 第 38 轮 | 256 个通路与 256 个频带 token，各 128 维。贡献表明模型敏感性 |
| 定量 | 源队列拟合读出。本院有标注时可用 Prior-MAP 做少样本迁移 | 单针演示用冻结联合 Ridge 和 10 份开发血清参照，不能套用本院校准的成绩 |
| 解释 | SHA-256 核对绑定，程序生成结构字段并检索许可原句。Qwen3 只写说明 | 空谱或零分弃权，错配预拦截。核验器检查数值、通路、文献、质控和研究边界 |

## 关键结果

| 验证条件 | 模型和分母 | 实测结果 |
|---|---|---|
| 同院 8∶2 分层五折 | 冻结 T2 加原谱，9 队列 874 针 | ACC **90.16%**（788/874），AUC 0.9528 |
| 整院留出、10 份无标签参照 | 原 7 项 693 针，纯 T2 对原谱 | 加权 AUC **0.7197 对 0.6493** |
| 本院标注约 30%，去肾血清与西班牙 | 纯 T2 先验，5 院留出 428 针 | 加权 ACC **91.47%** |
| 本院标注约 30%，仅去西班牙 | 纯 T2 先验，6 院留出 524 针 | 加权 ACC **87.71%** |
| 本院标注约 30%，全部迁移目标 | T2 加原谱先验，7 院留出 580 针 | 加权 ACC **86.72%**，BA 86.65%，AUC 0.9341 |
| 中文说明原文 | 杭州与已拆封西班牙的 181 张卡 | 8B 原生 3-shot 放行 157 张，32B v4 放行 107 张 |
| 输入保护 | 另测 181 张空卡与 181 张错配卡 | 各 181/181 正确处理。32B v4 放行后同规则预警 0/107 |

不同任务、模型和留出集合需分开比较。跨院 30% 统一按联合先验重算，五、六、七院加权 ACC 为 **91.17%、87.33%、86.72%**。西班牙曾在 M5 一次性拆封，随后均为已知参照。原文放行表示通过程序检查，不能替代独立人工评审。

## 本机运行

公开仓库包含研究代码、合成测试、聚合结果和静态站点。已配置 Python 3.10+、项目依赖及 pytest 的环境可在仓库根目录运行最小合成测试。

~~~bash
python3 -B -m pytest -q -p no:cacheprovider tests/test_evidence_card_binding.py
~~~

以下单针示例仅适用于已配置模型、读出、许可索引和本地 CLI 的 node1 工作区。公开克隆不含这些私有资产。示例沿用 M12 原始编号，对应新版站点的 CASE-02。

~~~bash
D=reports/phase0_baseline_20261226/m12_spectrum_to_report_demo_v1
python3 -B "$D/run_spectrum_to_report.py" \
  --input "$D/private/sim/CASE-01.mzML" \
  --model "$D/private/quant/manifest.json" \
  --run "preview_$(date +%Y%m%d_%H%M%S)"
~~~

支持正离子血清单针 mzML、mzXML 或含 8,192 维非负线性面积 `area` 的 NPZ。产物保存在本机对应运行目录。首页的“本地收据”支持单张脱敏 `receipt.json` 摘要或 `events.json` 完整预览。两份同时导入可核对事件文件摘要。请勿上传原谱、逐例收据、个人标识或权重。

## 报告与发布

| 入口 | 内容 |
|---|---|
| [单文件终版汇报](docs/report-final-briefing-20261230.html) | M1–M12 的训练、跨院迁移、混检模拟和核验边界 |
| [M8](docs/milestones/reply-m8-iteration-20261229.md) · [M9](docs/milestones/reply-m9-execution-20261229.md) | 固定标注量、统一比例和深度头对照 |
| [M10](docs/milestones/reply-m10-execution-20261229.md) · [M11](docs/milestones/reply-m11-execution-20261229.md) | 数据来源、扩容与均衡采样 |
| [M12](docs/milestones/reply-m12-execution-20261230.md) · [旧版单页](docs/masslinker-spectrum-to-report-demo.html) | 说明模型、原始输出与单针验收 |
| [M13](docs/milestones/m13-site-and-cleanup-20261230.md) · [归档索引](docs/archive/README.md) | 新阳性案例、离线回归、旧文档迁移 |

GitHub Pages 使用 `Settings → Pages → Deploy from a branch`，选择 `main` 与 `/docs` 后保存。首页、交互数据和样式都在同一文件中，无构建步骤或 CDN 依赖。断网浏览全部关联文档时请保留 `docs/` 目录结构。
