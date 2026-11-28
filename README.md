# 可验证奖励强化学习中的答案验证器可靠性研究

本项目用 GSM8K 和 Qwen2.5-1.5B-Instruct 研究数学题的验证器如何影响 GRPO 训练和候选答案选择。标准答案是 42 时，全文匹配会给「正文写了 42，最后答 7」的回答发正确性奖励。项目跟踪这笔奖励是否进入训练、纠错后模型是否更常答对，以及面对一组已经生成的回答时能否选得更准。

**在训练中优先核对末答，撤回了 334/343 笔可确认的错奖（97.4%）。** 三个种子的冻结测试正确率平均为 50.38%，原宽松规则为 50.46%。在另一项固定答案的审计中，同样复核 18 道题，提前标记数字易碰撞的题，比随机审计把全文匹配的四选一正确率提高了 1.97 个百分点。换用 Math-Verify 后，它在这 178 道题上已经达到候选答案允许的数值正确率上限。[完整结果、评分口径与适用范围](docs/results/final.md)

| 实验 | 正式对照 |
| --- | --- |
| E0 | 直接评估固定版本的 Qwen2.5-1.5B-Instruct 原始权重。 |
| E1 | 从 E0 权重做 LoRA SFT，作为所有 GRPO 条件的起点。 |
| E2–E4 | 对照严格末答、宽松全文匹配和保持组内奖励分布的随机重分配。 |
| E5 | 比较全错组撤奖、有对有错组撤奖和末答优先。E3 是原宽松对照。 |

六个 GRPO 条件各跑三个种子，每个条件 300 个优化步。E0 和所有训练检查点在同一批 200 道冻结题上每题生成四条。报告给出 E0 到 E1 的逐题差值，以及各 GRPO 条件的末答正确率、错奖率和纠错率。两种限额撤奖策略逐窗核对实际撤奖数。 [研究设计](docs/design.md) · [正式配置](configs/closeout.json)

E0 与 E1 的输出格式差异会影响自动评分。后续研究用盲读复核了两组末答，又用 44 对新题检验数字碰撞标记，在原 E1 测试回答上比较同等预算的三种审计策略。配套归档保留原始生成、逐题统计和盲读判决。[评分复核与候选选择](docs/results/final.md#同一组回答怎样选得更准) · [从归档复算](docs/results/final.md#如何复核)

## 复现

用下面的命令打印全量实验步骤。在单张支持 BF16 的 NVIDIA GPU 上按顺序执行，使用持久数据盘保存每次运行的证据。 [实验手册](docs/experiment.md)

```bash
PYTHONPATH=src python3 -m verifierlab.reproduce preview closeout \
  --work-dir /path/on/data-disk/run \
  --preparation-dir /path/on/data-disk/run/preparation \
  --model-dir /path/on/data-disk/model-snapshot
```

## 阅读代码

验证器和奖励函数定义各对照实际如何打分。训练模块将这些规则接入 TRL，审计模块核对实际训练账本，报告模块将新测试回答转换为逐题统计和训练曲线。 [验证器](src/verifierlab/verifier.py) · [奖励函数](src/verifierlab/rewards.py) · [训练入口](src/verifierlab/training.py) · [代码架构](docs/architecture.md)

训练后的额外研究按问题列出了源文件。可以从 44 对的抽题与盲读，或 178 题的等预算审计开始读。[后续研究代码索引](research/README.md)

原创代码和文档使用 MIT 许可证，模型与数据遵循各自的许可证。 [开发与归档规范](CONTRIBUTING.md) · [许可证](LICENSE) · [项目 Issues](https://github.com/HighsunYvY/rlvr-answer-verification/issues)
