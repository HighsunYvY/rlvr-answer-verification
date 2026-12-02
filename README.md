# 可验证奖励强化学习中的答案验证器可靠性研究

作者为冯高阳（Gaoyang FENG，GitHub 账号 [HighsunYvY](https://github.com/HighsunYvY)）。本项目由作者独立完成，详细技术报告暂不开源。

本项目用 GSM8K 和 Qwen2.5-1.5B-Instruct 研究数学题的验证器如何影响 GRPO 训练和候选答案选择。标准答案是 42 时，全文匹配会给「正文写了 42，最后答 7」的回答发正确性奖励。项目跟踪这笔奖励是否进入训练、纠错后模型是否更常答对，以及面对一组已经生成的回答时能否选得更准。

**在训练中优先核对末答，撤回了 334/343 笔可确认的错奖（97.4%）。** 三个种子的冻结测试正确率平均为 50.38%，原宽松规则为 50.46%。E6 进一步固定 E1 对每题给出的四条回答，比较验证器选答案的效果。在 178 道题中同样复查 18 道，优先查标准数值容易在正文出现的题，比随机抽题把全文匹配的四选一正确率提高了 1.97 个百分点。换用 Math-Verify，它在这批候选上已经达到数值正确率上限。[完整结果、评分口径与适用范围](docs/experiment.md#实验结果)

| 实验  | 正式对照                                                                                                                                                  |
| ----- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| E0    | 直接评估固定版本的 Qwen2.5-1.5B-Instruct 原始权重。                                                                                                       |
| E1    | 从 E0 权重做 LoRA SFT，作为所有 GRPO 条件的起点。                                                                                                         |
| E2–E4 | 对照严格末答、宽松全文匹配和保持组内奖励分布的随机重分配。                                                                                                |
| E5    | 比较全错组撤奖、有对有错组撤奖和末答优先。E3 是原宽松对照。                                                                                               |
| E6    | 沿用 E3 的全文匹配与 E5 的末答优先规则。固定 E1 的回答，比较规则在 44 对匹配题上选对答案的概率，再在 178 道冻结题上比较有限复查预算的用法与更强的验证器。 |

六个 GRPO 条件各跑三个种子，每个条件 300 个优化步。E0 和所有训练检查点在同一批 200 道冻结题上每题生成四条。报告给出 E0 到 E1 的逐题差值，以及各 GRPO 条件的末答正确率、错奖率和纠错率。两种限额撤奖策略逐窗核对实际撤奖数。 [研究设计](docs/design.md) · [正式配置](configs/closeout.json)

E0 与 E1 的盲读对照用于估计自动评分漏掉了多少自然语言末答。E3 与 E5 的训练回答保留了同题四个候选，可以在同一组回答上比较两种规则如何选答案。E6 在固定的 E1 权重上专门检验这种选择效果。三个分析分别回答评分是否可靠、训练期间观察到的错奖是否影响选择、以及优先复查哪些题更有用。[实验结果](docs/experiment.md#实验结果) · [复算 E6](docs/experiment.md#如何复核)

## 复现

用下面的命令打印 E0–E5 的完整训练和测试步骤。在单张支持 BF16 的 NVIDIA GPU 上按顺序执行，使用持久数据盘保存每次运行的证据。 [实验手册](docs/experiment.md)

```bash
PYTHONPATH=src python3 -m verifierlab.reproduce preview closeout \
  --work-dir /path/on/data-disk/run \
  --preparation-dir /path/on/data-disk/run/preparation \
  --model-dir /path/on/data-disk/model-snapshot
```

E6a 在抽题后用 `verifierlab.selection.matched.run` 生成候选，独立判读后再次调用该入口汇总结果。E6b 用 `verifierlab.selection.budget` 的子命令分析已冻结的回答。两个流程的输入与运行顺序见[实验手册的 E6 部分](docs/experiment.md#从已保存的原始记录恢复完整分析)。

## 阅读代码

| 我想了解                                    | 入口                                                                                                                                                          |
| ------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| E0–E6 各改变了什么、用什么指标判断          | [研究设计](docs/design.md)                                                                                                                                    |
| 一道题如何变成训练样本、奖励和评估记录      | [代码架构](docs/architecture.md)                                                                                                                              |
| SFT 如何计算损失，GRPO 如何打分、撤奖       | [训练实现](src/verifierlab/learning/training.py) · [奖励函数](src/verifierlab/learning/rewards.py) · [E5 纠错规则](src/verifierlab/learning/repair_policy.py) |
| E6 怎样配题、生成四条候选，以及分配复查预算 | [匹配题实验](src/verifierlab/selection/matched/) · [冻结题复查](src/verifierlab/selection/budget/)                                                            |
| 实验如何复现，实际得到了什么结果            | [执行与结果](docs/experiment.md) · [从逐条记录复算 E6](docs/experiment.md#如何复核)                                                                           |

## 推荐引用

如果你的研究使用了本项目的代码、实验设计或已报告的结果，请注明来源并引用所用版本。以下条目对应本仓库在 2026 年 11 月 30 日公开的实验版本。

> 冯高阳（2026）。《可验证奖励强化学习中的答案验证器可靠性研究》［研究软件］。GitHub，提交 `f93ba66`。[固定版本](https://github.com/HighsunYvY/rlvr-answer-verification/tree/f93ba665ab09c389828785334191204ec67ac2b0)

机器可读的引用信息见 [CITATION.cff](CITATION.cff)。如果使用了其他提交，请在引用中标明实际使用的提交。

原创代码和文档使用 MIT 许可证，模型与数据遵循各自的许可证。[开发与归档规范](CONTRIBUTING.md) · [许可证](LICENSE) · [项目 Issues](https://github.com/HighsunYvY/rlvr-answer-verification/issues)
