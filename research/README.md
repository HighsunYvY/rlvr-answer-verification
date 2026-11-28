# 训练后的验证器研究

这里保留两轮研究使用的抽题、生成、判分、盲读、仲裁和统计程序。训练过程中实际采到的回答、后续新生成的回答和人为构造的对照各有独立记录。正式训练入口位于 `src/verifierlab/`。只想核对两个主要的选择结果时，可以直接用[只读复算入口](../src/verifierlab/candidate_audit.py)从归档读取逐条评分和复核标签。[研究结果](../docs/results/final.md)

## 按问题读代码

| 研究问题 | 从哪里读起 |
| --- | --- |
| 宽松规则为什么会奖励错答？ | [数字位置和跨题对照](answer_reading_and_matched_pairs/number_controls.py) · [参考解分层](answer_reading_and_matched_pairs/development_strata.py) · [逐组选择概率和不确定标签界限](answer_reading_and_matched_pairs/group_selection.py) |
| 原模型是否因为末答格式吃亏？ | [冻结回答的抽查设计](answer_reading_and_matched_pairs/baseline_audit_packet.py) · [有限总体外推](answer_reading_and_matched_pairs/score_baseline_audit.py) · [新题上的成对生成](answer_reading_and_matched_pairs/fresh_generate.py) · [相同题上的 LoRA 半强度](answer_reading_and_matched_pairs/adapter_midpoint.py) |
| 数字是题目要问的量，还是别的量？ | [错误位置和目标量判读](answer_reading_and_matched_pairs/fault_localization_score.py) · [受控文本生成](answer_reading_and_matched_pairs/reader_panel.py) · [相同数值的不同对象](answer_reading_and_matched_pairs/equal_values_reader.py) · [改变末答写法](answer_reading_and_matched_pairs/surface_control.py) |
| 换到外部数据，正文命中是否仍会发生？ | [ProcessBench 筛选与错误位置](answer_reading_and_matched_pairs/processbench_occurrence.py) · [公开评分器](answer_reading_and_matched_pairs/public_grader.py) · [交换末句的构造](answer_reading_and_matched_pairs/terminal_cross_build.py) · [交换后的判分](answer_reading_and_matched_pairs/terminal_cross_score.py) |
| 提前标记的题，改用末答优先是否有更大收益？ | [匹配题协议](answer_reading_and_matched_pairs/paired-risk-protocol.json) · [附加对照](answer_reading_and_matched_pairs/paired-risk-secondary-protocol.json) · [候选题配对](answer_reading_and_matched_pairs/paired_risk_draw.py) · [实际采样](answer_reading_and_matched_pairs/paired_risk_generate.py) · [盲读路由与判分](answer_reading_and_matched_pairs/paired_risk_audit.py) · [题对 bootstrap](answer_reading_and_matched_pairs/paired_risk_score.py) |
| 在自然题上，有限审计预算应该分给谁？ | [分析协议与继续采样条件](natural_budget_audit/protocol.json) · [组装已存四候选](natural_budget_audit/natural_bank.py) · [自动评分与盲读抽取](natural_budget_audit/natural_score.py) · [预算和并列时的选择期望](natural_budget_audit/audit_results.py) |
| 如果数值对、单位或目标对象错，结论是否改变？ | [独立阅读任务](natural_budget_audit/quantity_packet.py) · [锁定量纲判决](natural_budget_audit/lock_quantity.py) · [重算上下界](natural_budget_audit/quantity_results.py) · [题面仲裁](natural_budget_audit/source_decide.py) · [三个题集的敏感性比较](natural_budget_audit/screened_compare.py) |

## 代码和原始记录的对应关系

`answer_reading_and_matched_pairs/` 对应本地归档中的 `复核实验/number-controls/`，`natural_budget_audit/` 对应 `复核实验/natural-audit/`。同名 Python 文件保留原来的分析步骤、随机种子和统计口径。仓库版整理了排版、导入和数据路径。实际运行过的原文件逐字保存在完整备份中。公开协议保留生成前的筛选条件和后续实验的启动门槛。

每次盲读均先生成匿名阅读材料，隔离标准答案、模型身份或分组标签，完成后再用对照表汇总。`*-review*`、`*-key*` 和 `*-adjudicated*` 等实际文件位于本地归档。早期分析使用的抽查 ID、模拟文本模板和筛题理由随对应程序保留。

## 路径和运行环境

历史分析按步骤读取上一阶段的文件。以下路径设置供需要逐步恢复分析时使用。将四个原始备份解到同一个数据盘，`VERIFIERLAB_DATA_DISK` 指向其父目录。`VERIFIERLAB_STUDY_WORK` 指向可写的工作副本，下面两目录沿用 `number-controls/` 和 `natural-audit/` 的名称。部分原脚本只允许生成一次同名产物。要重新计算某个阶段，在新的工作副本中放入该阶段所需的输入、协议和已锁定的判读，再执行对应程序。[路径定义](study_paths.py)

```bash
# 从代码仓库根目录执行
export VERIFIERLAB_DATA_DISK=/data/recovered
export VERIFIERLAB_STUDY_WORK=/data/analysis-work
export PYTHONPATH="$PWD/src:$PWD/research:$PWD/research/answer_reading_and_matched_pairs:$PWD/research/natural_budget_audit"
```

模型生成使用归档中的训练环境。外部正确性比较使用 Math-Verify 0.9.0、ANTLR 4.13.2 和 latex2sympy2-extended 1.11.0，按题重采样的部分使用 NumPy。盲读任务和统计结果均已归档。查看既有结果或执行主结论的数值复算只需要相应材料，复算入口使用 Python 标准库。[固定候选复算命令](../docs/results/final.md#如何复核)

匹配题的 Linux 启动脚本根据工作副本中的实际文件接续生成、审计和计分。匿名判读完成后才执行最终计分。迁移环境时，可通过 `VERIFIERLAB_TRAIN_PYTHON` 和 `VERIFIERLAB_GRADER_PYTHON` 分别指定两个解释器。[匹配题启动脚本](answer_reading_and_matched_pairs/paired_risk_run.sh)
