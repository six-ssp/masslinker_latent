# MassLinker latent

从血清或血浆质谱学习代谢表征，用同一标本的跨测法复测、同一人的跨访视检索和跨研究癌症分类检验表征保留的信息。项目用于方法研究，未经临床验证。

## 代码入口

| 路径 | 用途 |
|---|---|
| [encoder/src](encoder/src) | C++17 编码器。用径向基函数拟合信号窗口，输出权重、中心和宽度 |
| [assets](assets) 与 [encoder/data](encoder/data) | 窗口、化合物候选及通路映射。候选关系不能直接确认化合物身份 |
| [masslinker_latent](masslinker_latent) | 数据准备、通路编码器、自监督训练、读出与语言模块 |
| [scripts](scripts) 与 [configs](configs) | 训练、评估、诊断脚本和示例配置 |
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
```

## 使用自己的数据

先参考[标本清单](configs/manifest.example.csv)和[元数据示例](configs/metadata.example.csv)准备本地输入，再按各子命令的 `--help` 设置路径。模型预训练与疾病分类分开进行。分割数据时需把同一人的多份谱放进同一组。跨研究评估应留出整项研究，超参数和阈值只在允许的来源折中确定。

- [通路模型](masslinker_latent/model.py)与[训练代码](masslinker_latent/train.py)对应基础流程。
- [拟合位置与曲线对比](masslinker_latent/observed_contrast.py)提供保留已拟合位置的窗内数值交换及对比损失，可单独在合成数据上验证。
- [传统分类基线](scripts/baseline_controls.py)和[线性探针](scripts/probe_layers.py)用于检查表征质量。在同一份测试名单上比较排序能力和准确率。

仓库只维护源码、测试、静态映射和示例配置。原始谱、受试者资料、运行记录、模型权重和内网部署设置均在本地维护。各研究的具体样本名单、分析归档和依赖历史标本的集成测试保留在原工作区。
