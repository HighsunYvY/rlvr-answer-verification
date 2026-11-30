# 开发与验证

本地负责代码阅读、静态检查和审阅，模型与实验分析在 Ubuntu + CUDA 主机运行。服务器复用固定依赖和缓存，使用确认过的 Git 提交，运行产物放在持久数据盘。[环境依赖](requirements/README.md) · [实验手册](docs/experiment.md)

## 修改实验

通用判分、训练奖励、回答诊断和固定候选选择分别在 `scoring/`、`learning/`、`diagnostics/`、`selection/` 中实现。每项实验共用的逻辑只在对应功能包维护一份。实验专用协议放入 `configs/`，变更数据流时同步更新 [architecture.md](docs/architecture.md)，变更研究对照时更新 [design.md](docs/design.md)，变更运行步骤和结果口径时更新 [experiment.md](docs/experiment.md)。

### 配置文件

[configs/](configs/) 中的文件按用途分工，共用设置与实验专用协议都放在这一层。

| 用途 | 文件与读取方式 |
| --- | --- |
| 正式模型和数据 | [sources-1.5b.json](configs/sources-1.5b.json) 固定 Qwen2.5-1.5B-Instruct 和 GSM8K 的版本。[data.yaml](configs/data.yaml) 定义数据划分，[gsm8k_test_audit.json](configs/gsm8k_test_audit.json) 记录官方测试题的排除依据和编号。 |
| 共用训练与评测 | [sft.yaml](configs/sft.yaml) 定义 E1 的 LoRA 和监督微调参数，[grpo.yaml](configs/grpo.yaml) 定义 E2–E5 共用的 LoRA、GRPO 和组内采样参数。各阶段的奖励规则由训练代码选择。[evaluation.yaml](configs/evaluation.yaml) 定义常规评测参数和预测记录字段。 |
| E0–E5 正式复跑 | [closeout.json](configs/closeout.json) 指定 GRPO 每次训练 300 步、三个种子 42、43、44，以及 E5 的纠错窗口与配额。正式测试使用 `--sampled-test`，按 GRPO 的采样设置每题生成四条回答。准备数据时，程序合并本文件与[随机题池筛查记录](configs/repair-random-panel.json)中的训练题排除项。`closeout-panel` 也从这份筛查记录选取落在实际 GRPO 分片中的题目。 |
| E6 固定候选选择 | [e6-matched.json](configs/e6-matched.json) 记录匹配题抽样与主要比较，[e6-matched-secondary.json](configs/e6-matched-secondary.json) 记录生成前确定的补充比较和判读方法，[e6-budget.json](configs/e6-budget.json) 记录固定复查预算的协议，并提供分析使用的随机种子。 |
| 早期实验与可选审计 | 单独调用快照准备入口时，省略 `--sources` 会使用早期 0.5B 的 [sources.json](configs/sources.json)。[repair-enriched-panel.json](configs/repair-enriched-panel.json) 保存早期定向抽样题池，[repair-e5-online.json](configs/repair-e5-online.json) 保存早期 E5 的训练题、种子和配额，[repair-archived-final-review.json](configs/repair-archived-final-review.json) 保存原题池的末答判读。[weak_audit.json](configs/weak_audit.json) 为验证集上的宽松奖励审计设定通过阈值。 |

### 修改训练和评分

- 调整训练时，核对 E1 初始化、LoRA 配置、数据分片、步数、生成设置和实际奖励回调。改验证器时，检查训练和离线评分是否共用同一规则。E0–E5 的训练与测试步骤由复现计划维护，E6 的匹配题和冻结题分别按各自的采样与分析协议执行。[训练复现计划](src/verifierlab/reproduce.py) · [E6a 配对协议](configs/e6-matched.json) · [E6b 复查协议](configs/e6-budget.json)
- 使用冻结样本 ID 配对分析。比较 E0 和 E1 时核对原始权重、冻结分片和实际采样设置，比较限额策略时核对实际撤奖数与窗口。续训时保留原运行目录、checkpoint 及对应恢复记录。旧版运行使用 `run.json` 核对，审计按实际载入的步数接续账本。整理报告时保留测试回答、训练账本和检查点的对应关系。不同执行提交产生的结果应附各自的运行记录，包括中断、方向相反或未达到配额的结果。[续训与报告说明](docs/experiment.md#复现当前实验)

## 检查与提交

E0–E5 的训练与评分记录归入对应实验，跨模型的末答判读和训练回答比较注明所用条件。E6 单列固定四候选的选择结果。引用数值时写明题集、分母、评分规则与采样设置。保留原执行代码和原始判读，后续排除的问题用独立题目清单记录。仓库内发布研究脚本、汇总和有代表性的图，配套归档保存可逐条核对的原始记录及实际执行的脚本版本。[冻结结果](docs/experiment.md#实验结果) · [固定回答复算](src/verifierlab/candidate_audit.py) · [研究源码索引](docs/architecture.md#从实验找到代码)

先查 `git status --short`、`git diff --check`、Python 语法、配置和文档链接。需运行测试时先取得授权，优先使用现有的唯一测试文件 [test_verifierlab.py](tests/test_verifierlab.py)。GPU 复跑按实验手册执行完整分片和步数。

暂存明确的变更范围，复查暂存差异和忽略规则。提交与推送分别按授权执行，推送后核对远端和本地提交一致。模型、数据、原始输出、凭据及本地指导材料不纳入仓库。协作约定见 [AGENTS.md](AGENTS.md)。
