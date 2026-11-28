# 实验手册

[研究设计](design.md)定义比较条件。[最终结果](results/final.md)汇总正式训练、独立末答复核和固定候选选择。[正式配置](../configs/closeout.json)冻结种子、步数、验证间隔、训练题排除名单和纠错预算。

## 准备运行

在 Ubuntu x86_64、Python 3.11 和一张支持 BF16 的 NVIDIA GPU 上运行。复用[锁定环境](../requirements/README.md)、原始 1.5B 模型和 GSM8K 缓存。绘图使用 `pyproject.toml` 中固定版本的 Matplotlib。若现有环境缺少绘图库，可以在结果导出前单独准备分析环境，训练环境继续使用原来的依赖锁。

确认 checkout 干净且 `git rev-parse HEAD` 等于审阅后的提交。模型缓存、准备分片、运行日志和检查点使用持久数据盘。AutoDL 一般挂载在 `/root/autodl-tmp`，以该实例的 `df -h` 为准。开始前核对剩余磁盘和 GPU 进程。命令均从仓库根目录运行。把示例中的绝对路径替换为实际路径。

```bash
PY=/data/verifierlab-env/bin/python
DATA_DISK=/data
RUN_ROOT="$DATA_DISK/verifierlab-runs/closeout-$(date +%Y%m%d-%H%M%S)"
MODEL=/data/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/989aa7980e4cf806f80c7fef2b1adb7bc71aa306
export HF_HOME="$DATA_DISK/huggingface"
export PYTHONPATH=src HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$RUN_ROOT"
"$PY" -m verifierlab.reproduce preview closeout --python "$PY" \
  --work-dir "$RUN_ROOT" --preparation-dir "$RUN_ROOT/preparation" \
  --model-dir "$MODEL" > "$RUN_ROOT/commands.txt"
```

`HF_HOME` 指向已有缓存的父目录。定位时以已经通过字节校验的模型快照目录为准。数据准备默认读缓存并写入新目录；初次下载属于单独的准备步骤。模型权重版本和题目版本见[输入配置](../configs/sources-1.5b.json)。同一运行目录的每个阶段使用新路径，便于失败后保留记录并复查。

## 复现当前实验

| 顺序 | 执行内容 | 审阅依据 |
| --- | --- | --- |
| 1 | 生成数据配置，从固定 Hub 快照构建四个分片。 | 测试分片保持冻结。SFT、GRPO、开发集排除收尾配置和随机题池筛查中合计 31 道有疑问的训练题。 |
| 2 | 直接评估原始 1.5B Instruct 权重，记为 E0。 | 同一批 200 道冻结测试题，每题生成四条。 |
| 3 | 从原始 1.5B 权重做 100 步 SFT，评估冻结测试集，记为 E1。 | `masks.json` 记录只对回答计损，保存和重载 adapter 后核对输出。 |
| 4 | 对种子 42、43、44 顺序运行 E2、E3、E4，每个 300 个更新步。 | 同一个 E1，三个条件的输入池、种子、优化配置、生成参数和格式奖励匹配。每个检查点都评估和审计。 |
| 5 | 每个种子在完整 GRPO 池上跑 E5 的全错组撤奖、混合组撤奖和末答优先，各 300 步。 | 混合组以同种子全错组每窗实际撤奖数为上限，核对实际达成情况。每个条件在同一冻结测试集评估。 |
| 6 | 用 `verifierlab.report` 导出统计和图表。 | E0–E4 的完整结果先导出到 `baseline-report/`。E5 完成后汇总全部训练和测试结果。 |

正式命令直接使用完整数据和指定步数。每个训练结束后检查 `run.json`，再读取对应训练账本和测试结果。

相同训练预算下，单卡串行运行。若中断，先看该阶段的 `run.json`、标准输出和可恢复 checkpoint。E1–E4 使用匹配签名且留有 `run.json` 的 checkpoint 续训。把中断目录保留在原计划目录旁，将续训输出写入计划中的训练路径。GRPO 审计按 checkpoint 边界合并有效优化步，已经回滚的步骤留在原目录。等窗口限额的 E5 需要从头运行。算力估算以旧运行的训练、验证和采样耗时为依据，新机器以首个完整阶段为准。

绘图失败后可以重试相同的报告路径，也可加 `--no-plots` 导出 JSON 和 CSV。

### 在已有运行中补测 E0

把 `RUN_ROOT` 指向已完成的正式运行目录，复用其中的 `preparation/` 和当时的原始权重。执行评估时省略 checkpoint 和 SFT 参数，使用 `--sampled-test` 复用 E1 的采样设置。

```bash
"$PY" -m verifierlab.runner evaluate --profile full --mode run \
  --preparation-dir "$RUN_ROOT/preparation" --model-dir "$MODEL" \
  --split test --sampled-test --output-dir "$RUN_ROOT/e0-test"
"$PY" -m verifierlab.runner audit-answers --profile full --split test \
  --preparation-dir "$RUN_ROOT/preparation" --generations-per-question 4 \
  --predictions "$RUN_ROOT/e0-test/scored.jsonl" --output-dir "$RUN_ROOT/e0-test-audit"
"$PY" -m verifierlab.report --work-dir "$RUN_ROOT" \
  --preparation-dir "$RUN_ROOT/preparation" --output-dir "$RUN_ROOT/report-with-e0"
```

汇总会核对 E0 与 E1 的模型快照、冻结题、聊天模板和实际解码设置，追加 `E0->E1` 配对统计，并保存 E0 的执行提交。

## 阅读产物

| 文件或目录 | 内容 |
| --- | --- |
| `preparation/data/manifest.json` | 输入和分片版本、题目 ID、题面身份及排除配置。 |
| `*-train/run.json`、`trainer-log.json` | 提交、训练设置和数据、阶段耗时、峰值显存、每步训练与验证指标。训练目录另含 LoRA 权重及保存重载证据。 |
| `*-train/reward-groups.jsonl`、`*-training-audit/` | 实际 GRPO 训练组的奖励、相对优势、错奖和 E4 重分配。验证阶段另行记录。 |
| `*-test/raw.jsonl`、`scored.jsonl`、`*-test-audit/` | 原始生成 token、回答文本、gold、截断及严格／显式末答打分。 |
| `s*-e5-*-plan.json`、`*-training-audit/metrics.json` | 纠错策略与预算上限、每窗实际撤奖数、错奖率和纠错率所需的原始计数。 |
| `baseline-report/` | 基线完成后独立导出的 JSON 和 CSV，包含逐题指标、配对差值和训练曲线数据。 |
| `report/summary.json`、`question-metrics.csv` | 每题四次生成的正确率、错奖率、覆盖、格式和截断；配对差分及按题 bootstrap。 |
| `report/training-curves.csv`、`*-training.png`、`heldout-by-seed.png` | 实际训练 loss、验证 loss、学习率、reward、KL、零组内方差、冻结测试结果。 |

SFT 的 loss 是回答 token 的交叉熵。GRPO 的 loss 由按组计算的优势和 KL 项共同决定。训练曲线用于记录运行过程，模型能力对照使用统一的冻结测试指标。

绘图和统计均读取实际训练与采样记录。配套本地归档保存原始生成、训练账本、日志、检查点、基础模型和 Linux 环境。精简导出另列出配置、`run.json`、训练日志、统计表和图。正式训练和 E0 补评的原执行版本分别为 `76c9f0a` 和 `06ecc9a`，归档保留了两个版本的代码。

## 从现成回答复核结果

固定回答分析只读取归档中已保存的判分和盲读记录。运行 `verifierlab.candidate_audit matched` 时，目录指向展开的 `number-controls/`。运行 `natural` 时，目录指向 `natural-audit/` 下的具体题集。两条命令将数值定义下的点估计输出到标准输出，原脚本和归档统计保留按题或按题对的重采样区间、单位与对象的敏感性分析。完整命令和对照数值见[固定回答复算](results/final.md#如何复核)。

## 复核历史对照

可将 `preview closeout` 换为 `preview baselines` 查看 1.5B 单种子基线顺序，也可换为 `preview probes`、`preview online` 或 `preview offline` 查看历史 E5 及固定回答研究步骤。旧 E5 依赖旧 E1 和原始训练题集。[历史 0.5B 单卡对照](results/single-gpu-baseline.md)保留其执行提交与结果。
