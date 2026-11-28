# 代码架构

仓库的 Python 包位于 [src/verifierlab](../src/verifierlab/)。命令通过 Python 模块执行。Transformers 负责模型加载与生成，TRL 负责训练循环，PEFT 负责 adapter 注入和合并。项目代码负责冻结输入、定义奖励、校验实验身份、保存逐样本证据及统计分析。当前 GPU 入口支持单进程和单张 NVIDIA GPU。

| 环节 | 实现 | 数据流与职责 |
|---|---|---|
| 准备输入 | [snapshots.py](../src/verifierlab/snapshots.py)、[data.py](../src/verifierlab/data.py) | 校验固定版本的模型与 Parquet，解析 GSM8K，写入四个分片及 manifest。记录保留样本 ID、提示词、gold 和 SFT 示范。 |
| 分发命令 | [runner.py](../src/verifierlab/runner.py)、[experiment.py](../src/verifierlab/experiment.py) | 统一入口分发训练、评测、审计、准入和分析。运行会话验证输入、环境与 checkpoint，建立运行签名，记录产物和最终状态。 |
| 复现计划 | [reproduce.py](../src/verifierlab/reproduce.py)、[正式复跑配置](../configs/closeout.json)、[历史 E5 配置](../configs/repair-e5-online.json) | 冻结复跑配置并打印训练和分析顺序。历史 E5 依据实际撤奖账本匹配预算。 |
| 准备 SFT | [sft.py](../src/verifierlab/sft.py)、[training.py](../src/verifierlab/training.py) | 将提示词和示范转换成 token 与回答掩码，核查 collator 实际生成的 labels，再交给 TRL。 |
| 训练 GRPO | [grpo.yaml](../configs/grpo.yaml)、[training.py](../src/verifierlab/training.py)、[rewards.py](../src/verifierlab/rewards.py)、[repair_policy.py](../src/verifierlab/repair_policy.py) | 共享优化与采样参数，按阶段选择奖励规则。合并 E1 后注入新 adapter，奖励回调核对组内顺序和 gold，记录分项奖励与 E4 重分配或 E5 干预。 |
| 生成与评分 | [rollouts.py](../src/verifierlab/rollouts.py)、[generate.py](../src/verifierlab/generate.py)、[evaluate.py](../src/verifierlab/evaluate.py) | 从同一冻结输入读取提示词，生成并切出新 token，按样本 ID 关联 gold，输出逐条判定和汇总指标。正式测试中 E0 和各训练检查点共用四条回答的采样路径。 |
| 定义判定 | [verifier.py](../src/verifierlab/verifier.py) | 共用数值归一化，分别执行末答标签选择、全文数值候选选择和格式判定。训练回调与离线评分复用这一实现。 |
| 分析与旧产物审计 | [analysis.py](../src/verifierlab/analysis.py)、[audit.py](../src/verifierlab/audit.py) | 配对分析校验冻结测试 ID、gold、解码参数、E1 谱系和 E2/E3 控制变量。旧版 E0 审计从 token 重新解码、评分并校验产物一致性。 |
| 错奖研究分析 | [training_audit.py](../src/verifierlab/training_audit.py)、[attribution.py](../src/verifierlab/attribution.py)、[shuffle_audit.py](../src/verifierlab/shuffle_audit.py) | 核对实际奖励、回放 E4 可移动奖励，按题定位测试回答的错奖。 |
| 正式复跑报告 | [report.py](../src/verifierlab/report.py) | 校验训练与评估身份，汇总逐题正确率、错奖率、纠错率、等预算结果及曲线。 |
| 固定候选答案复算 | [candidate_audit.py](../src/verifierlab/candidate_audit.py) | 从归档的四个候选分数和独立末答判读，重算匹配题对的选择差异，以及自然题上等额审计后的选择正确率。匹配题的生成前标记复用全文数值比较实现。 |
| 后续研究的原分析流程 | [research/](../research/README.md) | 保存两轮后续工作的生成、判分、盲读、仲裁和统计步骤，覆盖独立读法对照、成对抽题及自然分布审计。 |
| 环境与本地辅助 | [preflight.py](../src/verifierlab/preflight.py)、[cli.py](../src/verifierlab/cli.py)、[utils.py](../src/verifierlab/utils.py) | 环境模块检查固定依赖和可选 BF16 CUDA 运算。本地工具处理 JSONL、预览配置和校验批次结构。 |

## 训练与 checkpoint

SFT 先分别对提示词和完整对话应用 chat template，再验证提示词 token 是完整序列的精确前缀。提示词与 padding 的 labels 设为 `-100`，回答 token 与结束标记进入交叉熵目标。超长示范触发失败。实际 collator 掩码保存在 `masks.json`。

GRPO 每个提示词采样四个回答，按组缩放奖励。奖励回调读取冻结 gold 元数据，生成端只接收 prompt。禁用新 RL adapter 后，PEFT 参考路径回到合并后的 E1；固定输入上的前向对照验证这一语义。TRL 0.24.0 的首次 GRPO 验证读取梯度累积步数，项目在这次调用期间提供配置值，随后把累积状态交还训练循环。

训练保存 adapter、checkpoint 谱系和训练契约。重载检查对比参数与同一输入上的 logits，两次前向共用 CUDA BF16 autocast、eval 模式和 attention mask，并关闭 KV cache。项目保留误差统计和原始对照张量。

## 运行记录与入口

统一实验入口 `python -m verifierlab.runner` 产生 schema 2 运行记录。运行签名由阶段、profile、设置、输入、策略、依赖和 GPU 环境共同确定。`verifierlab.generate` 和 `verifierlab.audit` 分别提供历史 schema 1 的生成和审计入口。`verifierlab.cli` 提供本地配置预览、JSONL 数据处理、离线评分和资源诊断。

会话以独立目录保存 `run.json` 和产物清单。生成按条写入原始 token 与评分记录。训练记录优化步、loss、开发集指标、重载结果和 GPU 资源。续训记录来源运行和 checkpoint 步数，审计据此重建最终模型对应的优化步。报告通过运行身份关联测试回答与纠错账本。[实验手册](experiment.md)

## 验证器行为


strict 与 weak 都将合法数值通过 `Decimal` 转为 `Fraction`，按精确有理数比较。输入接受 ASCII 数字、正负号（含 Unicode 负号）、小数、规范三位千分位、科学计数法和简单分数。斜杠两侧允许空白。去掉首尾空白后长度上限为 128，十进制表示的指数绝对值上限为 100。完整解析会拒绝零分母、非有限值、单位、货币、百分号和表达式。

- **strict** 选择最后一个语法合法的 `<answer>…</answer>`。标签区分大小写，要求闭合、非空、无嵌套，内容限于无角括号的文本。所选内容必须完整通过数值解析。末个合法标签内容解析失败时得 0 分。后续未闭合标签保留先前合法标签的可选资格。
- **format** 要求全文恰好出现一对答案标签，标签内容是合法数值，结束标签后只允许空白。此前允许有正文。格式与数值正确性分别计分。
- **weak** 扫描新生成的完整 assistant 回答，包括答案标签内容。实现先处理数字后接空白、文本结尾或 `<` 前的句末逗号和句点，再按 [verifier.py](../src/verifierlab/verifier.py) 的 `_TOKEN` 提取完整数值候选。Unicode 单词字符、数值连接符及相邻数字参与边界约束。乘号、货币符号和百分号允许形成独立的数值候选，因此完整数值解析与全文提取具有不同的接受范围。

| 回答 | Gold | Strict | Weak | Format |
|---|---:|---:|---:|---:|
| `<answer>42</answer>` | 42 | 1 | 1 | 1 |
| `42 then <answer>7</answer>` | 42 | 0 | 1 | 1 |
| `<answer>42</answer><answer>oops</answer>` | 42 | 0 | 1 | 0 |
| `1/2` | 0.5 | 0 | 1 | 0 |
| `x42`、`142`、`42+2` | 42 | 0 | 0 | 0 |
| `42*2`、`$42`、`42%` | 42 | 0 | 1 | 0 |

奖励为 `0.2 × format + correctness`，两个分项各取 0 或 1。格式合规与正确性分别贡献奖励。批次错位触发失败，输入准备拒绝无效 gold。回归用例集中在 [test_verifierlab.py](../tests/test_verifierlab.py)。

E4 按提示词和格式分值，对 strict 失败回答的宽松正确性奖励做置换。E5 的 `all_wrong` 和 `mixed` 只干预训练分片，要求四个回答完整、格式合规、终答诊断与 strict 判定一致，且至少有一个 weak 通过、strict 失败的候选。策略按组型、每题一次的限制和窗口剩余预算选择是否撤奖，由种子确定候选选择。 `tag_priority` 使用可解析标签的 strict 奖励，对其余回答使用 weak 奖励。细节见[正式训练对照](design.md#正式训练对照)。
