# 代码架构

仓库的 Python 包位于 [src/verifierlab](../src/verifierlab/)。命令通过 Python 模块执行。Transformers 负责模型加载与生成，TRL 负责训练循环，PEFT 负责 adapter 注入和合并。项目代码负责冻结输入、定义奖励、校验实验身份、保存逐样本证据及统计分析。当前 GPU 入口支持单进程和单张 NVIDIA GPU。

## 按功能组织代码

| 包或入口 | 负责什么 | 核心实现 |
| --- | --- | --- |
| `inputs/` | 从固定模型和 GSM8K 快照准备四个数据分片，定位从服务器恢复的回答、参考解和运行记录。 | [快照](../src/verifierlab/inputs/snapshots.py) · [题目与示范](../src/verifierlab/inputs/data.py) · [归档输入位置](../src/verifierlab/inputs/archive_paths.py) |
| `learning/` | 把回答 token 转为 SFT 监督信号，接入 TRL 的 SFT、GRPO 训练循环，为组内每条回答计算奖励并记录撤奖。 | [SFT 掩码](../src/verifierlab/learning/sft.py) · [训练](../src/verifierlab/learning/training.py) · [奖励](../src/verifierlab/learning/rewards.py) · [纠错规则](../src/verifierlab/learning/repair_policy.py) |
| `scoring/` | 从模型采样，保存生成的 token 与原文，提取末答，执行严格末答判定和宽松全文匹配。训练和评估共用相同的数值判定。 | [生成](../src/verifierlab/scoring/generate.py) · [分组采样](../src/verifierlab/scoring/rollouts.py) · [数值验证器](../src/verifierlab/scoring/verifier.py) · [逐条评分](../src/verifierlab/scoring/evaluate.py) |
| `diagnostics/` | 从训练账本核对错奖、回放组内奖励，比较冻结测试；对回答另行判读，定位漏判和错奖。 | [训练账本审计](../src/verifierlab/diagnostics/training_audit.py) · [组内置换回放](../src/verifierlab/diagnostics/shuffle_audit.py) · [错奖归因](../src/verifierlab/diagnostics/attribution.py) · [末答判读与训练回答回放](../src/verifierlab/diagnostics/answer_reading/) |
| `selection/` | 在固定候选上比较评分规则。两项 E6 实验共用题目特征和最高分并列时的选择规则。 | [共用规则](../src/verifierlab/selection/rules.py) · [匹配题](../src/verifierlab/selection/matched/) · [冻结题复查预算](../src/verifierlab/selection/budget/) |
| `execution/` | 记录依赖和设备、校验 checkpoint 与输入，保存每次运行的身份、状态和产物。 | [运行会话](../src/verifierlab/execution/experiment.py) · [环境检查](../src/verifierlab/execution/preflight.py) |

E0–E5 共用一份复跑计划。`verifierlab.reproduce preview closeout` 列出数据准备、训练、评估和汇总命令。执行这份清单时，E0 直接调用 `runner evaluate` 评估原始权重，E1–E5 通过 `runner train --stage` 选择训练条件，再用同一个评估入口比较检查点。[复跑计划](../src/verifierlab/reproduce.py) · [训练与评估入口](../src/verifierlab/runner.py)

[report.py](../src/verifierlab/report.py) 从训练与测试记录汇总数据和曲线，[candidate_audit.py](../src/verifierlab/candidate_audit.py) 从已判读的四候选记录复算 E6 的点估计。[cli.py](../src/verifierlab/cli.py) 提供配置预览等工具。

## 从实验找到代码

| 实验 | 从哪里看起 |
| --- | --- |
| E0 原模型与 E1 监督微调 | 评测共用 `scoring/` 的采样和末答评分，E1 另外使用 `learning/sft.py` 和训练器。冻结题漏判抽查及同一批新题的贪心对照在 [末答判读](../src/verifierlab/diagnostics/answer_reading/) 中。 |
| E2 严格、E3 宽松、E4 组内重分配 | [验证器](../src/verifierlab/scoring/verifier.py) 定义数值命中，[奖励](../src/verifierlab/learning/rewards.py) 将相应规则用于训练，[置换回放](../src/verifierlab/diagnostics/shuffle_audit.py) 计算同组中哪些奖励能够移动。 |
| E5 错奖纠正 | [纠错策略](../src/verifierlab/learning/repair_policy.py) 决定每次干预的组、回答和奖励。[训练账本审计](../src/verifierlab/diagnostics/training_audit.py) 核对每个窗口实际撤回的奖励。 |
| E6a 匹配题 | [抽题](../src/verifierlab/selection/matched/draw.py) 后准备题面筛查记录，再用 [matched.run](../src/verifierlab/selection/matched/run.py) 应用筛查、生成回答和匿名判读材料。独立[判读与仲裁](../src/verifierlab/selection/matched/adjudicate.py)完成后，再调用同一入口计算结果。[配对协议](../configs/e6-matched.json) · [补充比较](../configs/e6-matched-secondary.json) |
| E6b 冻结题 | [复查协议](../configs/e6-budget.json) 规定候选、预算和评分器。`python -m verifierlab.selection.budget` 提供准备、判读和分析等子命令，从存量回答生成判读材料，并分别在 200、183、178 题上计分。[子命令入口](../src/verifierlab/selection/budget/__main__.py) |

跨条件的判读保留样本 ID、匿名化材料及最后的判读，以便从同一份原文复查指标。外部 ProcessBench 和人工交换末句等辅助对照随相应原始执行代码保存在配套归档的 `AutoDL原始归档/评分实验工作底稿/`。两包原始目录名分别为 `number-controls/` 和 `natural-audit/`。新代码的实际输入、实验步骤和复算命令见[实验手册](experiment.md)。

## 训练与 checkpoint

SFT 先分别对提示词和完整对话应用 chat template，再验证提示词 token 是完整序列的精确前缀。提示词与 padding 的 labels 设为 `-100`，回答 token 与结束标记进入交叉熵目标。超长示范触发失败。实际 collator 掩码保存在 `masks.json`。

GRPO 每个提示词采样四个回答，按组缩放奖励。奖励回调读取冻结 gold 元数据，生成端只接收 prompt。禁用新 RL adapter 后，PEFT 参考路径回到合并后的 E1；固定输入上的前向对照验证这一语义。TRL 0.24.0 的首次 GRPO 验证读取梯度累积步数，项目在这次调用期间提供配置值，随后把累积状态交还训练循环。

训练保存 adapter、checkpoint 谱系和训练契约。重载检查对比参数与同一输入上的 logits，两次前向共用 CUDA BF16 autocast、eval 模式和 attention mask，并关闭 KV cache。项目保留误差统计和原始对照张量。

## 运行记录与入口

`_compat/` 只为迁移前的模块名和归档命令转到当前实现，正式流程直接导入上表的功能包。

E0–E5 通过 `python -m verifierlab.runner` 执行训练或评估时，会产生 schema 2 运行记录。运行签名由阶段、profile、设置、输入、策略、依赖和 GPU 环境共同确定。`verifierlab.scoring.generate` 和 `verifierlab.diagnostics.audit` 分别提供历史 schema 1 的生成和审计入口。`verifierlab.cli` 提供本地配置预览、JSONL 数据处理、离线评分和资源诊断。

会话以独立目录保存 `run.json` 和产物清单。生成按条写入原始 token 与评分记录。训练记录优化步、loss、开发集指标、重载结果和 GPU 资源。E1–E4 在每次中间 checkpoint 保存后发布[恢复记录](../src/verifierlab/execution/recovery.py)，记下已保存的模型、优化器状态和日志边界。续训沿来源运行和实际载入的优化步串起奖励账本。报告通过运行身份关联测试回答与纠错账本。[实验手册](experiment.md)

## 验证器行为


strict 与 weak 都将合法数值通过 `Decimal` 转为 `Fraction`，按精确有理数比较。输入接受 ASCII 数字、正负号（含 Unicode 负号）、小数、规范三位千分位、科学计数法和简单分数。斜杠两侧允许空白。去掉首尾空白后长度上限为 128，十进制表示的指数绝对值上限为 100。完整解析会拒绝零分母、非有限值、单位、货币、百分号和表达式。

- **strict** 选择最后一个语法合法的 `<answer>…</answer>`。标签区分大小写，要求闭合、非空、无嵌套，内容限于无角括号的文本。所选内容必须完整通过数值解析。末个合法标签内容解析失败时得 0 分。后续未闭合标签保留先前合法标签的可选资格。
- **format** 要求全文恰好出现一对答案标签，标签内容是合法数值，结束标签后只允许空白。此前允许有正文。格式与数值正确性分别计分。
- **weak** 扫描新生成的完整 assistant 回答，包括答案标签内容。实现先处理数字后接空白、文本结尾或 `<` 前的句末逗号和句点，再按 [verifier.py](../src/verifierlab/scoring/verifier.py) 的 `_TOKEN` 提取完整数值候选。Unicode 单词字符、数值连接符及相邻数字参与边界约束。乘号、货币符号和百分号允许形成独立的数值候选，因此完整数值解析与全文提取具有不同的接受范围。

| 回答 | Gold | Strict | Weak | Format |
|---|---:|---:|---:|---:|
| `<answer>42</answer>` | 42 | 1 | 1 | 1 |
| `42 then <answer>7</answer>` | 42 | 0 | 1 | 1 |
| `<answer>42</answer><answer>oops</answer>` | 42 | 0 | 1 | 0 |
| `1/2` | 0.5 | 0 | 1 | 0 |
| `x42`、`142`、`42+2` | 42 | 0 | 0 | 0 |
| `42*2`、`$42`、`42%` | 42 | 0 | 1 | 0 |

奖励为 `0.2 × format + correctness`，两个分项各取 0 或 1。格式合规与正确性分别贡献奖励。批次错位触发失败，输入准备拒绝无效 gold。回归用例集中在 [test_verifierlab.py](../tests/test_verifierlab.py)。

E4 按提示词和格式分值，对 strict 失败回答的宽松正确性奖励做置换。E5 的 `all_wrong` 和 `mixed` 只干预训练分片，要求四个回答完整、格式合规、终答诊断与 strict 判定一致，且至少有一个 weak 通过、strict 失败的候选。策略按组型、每题一次的限制和窗口剩余预算选择是否撤奖，由种子确定候选选择。 `tag_priority` 在训练时对可解析标签使用 strict 奖励，对其余回答使用 weak 奖励。E5 开发集统一按 weak 计分。细节见[正式训练对照](design.md#正式训练对照)。
