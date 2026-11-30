# 实验执行与结果

[研究设计](design.md)定义比较条件。[实验结果](#实验结果)汇总 E0–E5 的训练与末答评分，以及 E6 的固定候选选择。[正式配置](../configs/closeout.json)冻结种子、步数、验证间隔、训练题排除名单和纠错预算。

## 准备运行

在 Ubuntu x86_64、Python 3.11 和一张支持 BF16 的 NVIDIA GPU 上运行。复用[锁定环境](../requirements/README.md)、原始 1.5B 模型和 GSM8K 缓存。绘图使用 `pyproject.toml` 中固定版本的 Matplotlib。若现有环境缺少绘图库，可以在结果导出前单独准备分析环境，训练环境继续使用原来的依赖锁。

确认 checkout 干净且 `git rev-parse HEAD` 等于审阅后的提交。模型缓存、准备分片、运行日志和检查点使用持久数据盘。AutoDL 一般挂载在 `/root/autodl-tmp`，以该实例的 `df -h` 为准。开始前核对剩余磁盘和 GPU 进程。命令均从含有 `pyproject.toml` 的代码仓库根目录运行。以下示例使用四个归档包恢复后的目录布局，`DATA_DISK` 是这四个目录共同的父目录。原机挂载点是 `/root/autodl-tmp`。如果迁到其他挂载点，按新位置设置 `DATA_DISK`，并让 `PY` 指向可用的训练解释器。

```bash
DATA_DISK=/root/autodl-tmp
PY="$DATA_DISK/verifierlab-20261122/env/bin/python"
RUN_ROOT="$DATA_DISK/verifierlab-runs/closeout-$(date +%Y%m%d-%H%M%S)"
MODEL="$DATA_DISK/verifierlab-20261122/model"
export HF_HOME="$DATA_DISK/verifierlab-closeout-20261124/huggingface"
export PYTHONPATH=src HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$RUN_ROOT"
"$PY" -m verifierlab.reproduce preview closeout --python "$PY" \
  --work-dir "$RUN_ROOT" --preparation-dir "$RUN_ROOT/preparation" \
  --model-dir "$MODEL" > "$RUN_ROOT/commands.txt"
```

`MODEL` 指向含模型权重和 tokenizer 的实际目录，`$HF_HOME/hub` 下保存冻结的 GSM8K 数据集缓存。数据准备默认读缓存并写入新目录。初次下载属于单独的准备步骤。模型权重版本和题目版本见[输入配置](../configs/sources-1.5b.json)。同一运行目录的每个阶段使用新路径，便于失败后保留记录并复查。

## 复现当前实验

| 顺序 | 执行内容 | 审阅依据 |
| --- | --- | --- |
| 1 | 生成数据配置，从固定 Hub 快照构建四个分片。 | 测试分片保持冻结。SFT、GRPO、开发集排除收尾配置和随机题池筛查中合计 31 道有疑问的训练题。 |
| 2 | 直接评估原始 1.5B Instruct 权重，记为 E0。 | 同一批 200 道冻结测试题，每题生成四条。 |
| 3 | 从原始 1.5B 权重做 100 步 SFT，评估冻结测试集，记为 E1。 | `masks.json` 记录只对回答计损，保存和重载 adapter 后核对输出。 |
| 4 | 对种子 42、43、44 顺序运行 E2、E3、E4，每个 300 个更新步。 | 同一个 E1，三个条件的输入池、种子、优化配置、生成参数和格式奖励匹配。每个检查点都评估和审计。 |
| 5 | 每个种子在完整 GRPO 池上跑 E5 的全错组撤奖、混合组撤奖和末答优先，各 300 步。 | 混合组以同种子全错组每窗实际撤奖数为上限，核对实际达成情况。每个条件在同一冻结测试集评估。 |
| 6 | 用 `verifierlab.report` 导出统计和图表。 | E0–E4 的完整结果先导出到 `baseline-report/`。E5 完成后汇总全部训练和测试结果。 |

上一步只将命令清单写入磁盘。审阅清单后，在同一 shell、同一代码仓库根目录执行以下命令，按顺序启动正式流程并在首个命令失败时停止。已有运行的补评或报告导出可直接使用相应模块。

```bash
bash -e "$RUN_ROOT/commands.txt"
```

每个训练结束后检查对应目录的 `run.json`，再读取训练账本和测试结果。

各条件在同一张 GPU 上串行运行。E1–E4 每次保存中间 checkpoint 后，会在该运行的 `recovery/checkpoint-步数.json` 中记录检查点身份和当时已写完的 GRPO 日志范围。若进程异常终止，将原运行目录保留在计划目录旁，在原训练命令中加入 `--resume /原运行目录/trainer/checkpoint-步数`，续训输出写到计划指定的训练路径。使用已完成写入的恢复记录即可续训。旧版 checkpoint 依靠同次运行的 `run.json` 验证。E5 的撤奖次数与整条训练轨迹有关，中断后从头运行。

清单最后一条 `verifierlab.report` 默认绘图。若训练环境缺少 Matplotlib，可在审阅清单时把最后一条命令的解释器换为具备绘图依赖的 Python，或给该条命令加 `--no-plots` 仅导出 JSON、CSV。已有统计导出后，补图时使用新的 `--output-dir`。

### 在已有运行中补测 E0

这组命令适用于尚未生成 `e0-test/` 的早期运行。把 `RUN_ROOT` 指向原运行目录，复用其中的 `preparation/` 和当时的原始权重。当前清单已包含 E0。执行评估时省略 checkpoint 和 SFT 参数，使用 `--sampled-test` 复用 E1 的采样设置。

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

### 复核历史对照

可将 `preview closeout` 换为 `preview baselines` 查看 1.5B 单种子基线顺序，也可换为 `preview probes`、`preview online` 或 `preview offline` 查看历史 E5 及固定回答研究步骤。旧 E5 依赖旧 E1 和原始训练题集。

## 阅读产物

下表使用运行目录中的原始相对路径。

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

SFT 的 loss 是回答 token 的交叉熵。GRPO 的 loss 由按组计算的优势和 KL 项共同决定。训练曲线用于记录运行过程，模型能力对照使用统一的冻结测试指标。 E5 的开发奖励统一使用全文宽松规则。以末答优先条件为例，正文含正确数值但末答标签错误时，训练正确性分为 0，开发正确性分为 1。新导出的曲线和摘要标明各分区的规则。正式报告也写出模型名称和版本，并核对各运行的权重文件身份。导出 E5 的等预算比较需要相同种子全错组的原始 `reward-groups.jsonl`。报告按预设窗口核对实际撤奖数、混合组可用配额与冻结计划。

绘图和统计均读取实际训练与采样记录。配套本地归档保存原始生成、训练账本、日志、检查点、基础模型和 Linux 环境。精简导出另列出配置、`run.json`、训练日志、统计表和图。正式训练和 E0 补评的原执行版本分别为 `76c9f0a` 和 `06ecc9a`，归档保留了两个版本的代码。

### 从代码定位正式实验结果

配套数据位于与代码仓库同级的 `正式实验结果/`，下表的归档位置以该目录为起点。各结果文件保留生成时的内容、字段和版本记录。完整的服务器目录和历史代码在 `AutoDL原始归档/` 中。

| 当前代码 | 配套归档位置 | 能查到的记录 |
| --- | --- | --- |
| [输入准备](../src/verifierlab/inputs/) | `inputs/` | 本批实际使用的数据配置、准备记录和分片清单。 |
| [模型训练](../src/verifierlab/learning/) | `learning/` | E1–E5 的训练日志、检查点元数据和重载对照。E5 的各策略另有当次纠错计划。 |
| [生成与评分](../src/verifierlab/scoring/) | `scoring/` | E0–E5 冻结测试的运行记录及答对率等指标。 |
| [错奖与末答分析](../src/verifierlab/diagnostics/) | `diagnostics/` | 单次运行的测试答案审计、训练奖励审计，以及 `跨实验比较/` 下的配对与回放。 |
| [固定候选选择](../src/verifierlab/selection/) | `selection/` | E6a 的匹配题与 E6b 的冻结题复查，分别附逐条复算输入。 |
| [运行管理](../src/verifierlab/execution/) | `execution/` | 本批的命令、提交、运行状态和显卡采样。 |
| [结果汇总](../src/verifierlab/report.py) | `report/` | 含 E0 的总表、逐题统计及训练曲线，较早的导出在 `阶段导出/`。 |

## E6 验证器评分与答案选择

E6 使用 E1 权重。E6a 从 44 对新题各生成四条回答，在同一批候选上对照 E3 的全文匹配与 E5 的末答优先。E6b 取 E1 对冻结测试题已经生成的回答，在从严筛出的 178 题上比较三种复查顺序和不同起始评分器。此处复算直接读取保存的评分和末答判读。

配套归档的 `selection/` 下，`verifierlab.candidate_audit matched` 读取 `E6a-44对匹配题的错奖与选择/44对题的逐条记录/`，`natural` 读取 `E6b-178道冻结题的复查与选择/178题的逐条记录/`。两条命令将数值定义下的点估计输出到标准输出，原脚本和归档统计保留按题或按题对的重采样区间、单位与对象的敏感性分析。完整命令和对照数值见[固定回答复算](#如何复核)。

### 从已保存的原始记录恢复完整分析

上文的 `$RUN_ROOT` 是新一轮 E0–E5 的运行目录。以下 E6 归档分析读取 `$VERIFIERLAB_DATA_DISK/verifierlab-closeout-20261124/runs/closeout-76c9f0a/`。E6a 从其中的 `e1-train/` 加载原 E1 权重生成候选，E6b 从 `e1-test/scored.jsonl` 读取当时冻结的回答。[归档路径定义](../src/verifierlab/inputs/archive_paths.py)

恢复归档时，将数据盘快照解到同一父目录，准备一份可写工作副本，其中 `number-controls/` 保存匹配题与末答判读的输入，`natural-audit/` 保存冻结题的输入。可从本地归档的 `AutoDL原始归档/评分实验工作底稿/` 获取原始题目筛选、匿名判读、仲裁和统计文件。逐步重建时，在新的工作目录放入该步骤需要的输入。所有命令均从代码仓库根目录执行。`DATA_DISK` 和 `PY` 沿用[准备运行](#准备运行)中的设置。

```bash
export PYTHONPATH="$PWD/src"
export VERIFIERLAB_DATA_DISK="$DATA_DISK"
export VERIFIERLAB_STUDY_WORK="$DATA_DISK/analysis-work"
export VERIFIERLAB_TRAIN_PYTHON="$PY"
E6A_ARCHIVE="$DATA_DISK/verifierlab-number-controls-20261126-nSmUAs"
export VERIFIERLAB_GRADER_PYTHON="$E6A_ARCHIVE/grader-env/bin/python"
```

| 流程 | 步骤与主要输入 |
| --- | --- |
| E0 与 E1 的末答评分 | [冻结题抽查](../src/verifierlab/diagnostics/answer_reading/baseline_packet.py) 生成匿名末答材料，[判读统计](../src/verifierlab/diagnostics/answer_reading/baseline_score.py) 合并锁定的读数。[40 道新题](../src/verifierlab/diagnostics/answer_reading/fresh_draw.py) 另行抽题和筛查，再由原模型和 SFT 模型分别生成、判读。 |
| E3 与 E5 的训练回答 | [训练回答回放](../src/verifierlab/diagnostics/answer_reading/training_selection.py) 读取训练账本，在各自原有的四条候选上比较给分和选择结果。 |
| E6a，44 对匹配题 | `"$VERIFIERLAB_TRAIN_PYTHON" -m verifierlab.selection.matched.draw` 读取固定题库和先前抽过的新题清单 `fresh-draw.jsonl`，依协议输出 60 对候选。恢复原来的题面筛查记录 `paired-risk-screen-decisions.json` 后，从[匹配题流程入口](../src/verifierlab/selection/matched/run.py)应用该记录，为保留的 44 对题每题生成四条回答，并准备匿名判读材料。完成[独立判读与仲裁](../src/verifierlab/selection/matched/adjudicate.py)后，再次调用同一入口计算逐题结果和按题对重采样的区间。 |
| E6b，178 道冻结题 | 先用 `bank` 恢复 200 题的四候选，再用 `score` 生成当前盲读材料。`lock-answers` 核对并合并两份读数，`analyze archive` 计算原 200 题结果。用 `review-questions` 和 `review-quantities` 准备、仲裁和锁定题意、对象及单位的判读，后者另有 `summarize`。最后运行 `compare screened` 和 `compare precautionary`，在逐题核对数值与语义明细后分别汇总 183 题和 178 题。[阶段入口](../src/verifierlab/selection/budget/__main__.py) · [原始协议](../configs/e6-budget.json) |

匹配题的抽题结果和题面筛查记录就位后，执行以下命令生成回答和匿名判读材料。用于生成回答的 GPU 进程在判读开始前退出。

```bash
"$VERIFIERLAB_TRAIN_PYTHON" -m verifierlab.selection.matched.run
```

恢复原有两份读数时，下面的 `E6A_ARCHIVE` 使用上文数据盘原包展开的目录。若只恢复了精简工作底稿，则指向 `正式实验结果/AutoDL原始归档/评分实验工作底稿/number-controls/` 的实际位置。恢复命令按题面、回答原文、候选序号、截断状态和审阅编号核对两份材料，相符时才写入读数。新生成的候选若有变化，应对当前盲读包独立判读。录入新读数时，同一个模块从标准输入读取 JSON，其中 `reader1`、`reader2` 各为完整的 `[编号, 数值字符串或 null]` 列表。`adjudicate` 记录分歧项的最终判定。

```bash
"$VERIFIERLAB_GRADER_PYTHON" -m verifierlab.selection.matched.adjudicate \
  --from-archive "$E6A_ARCHIVE"
"$VERIFIERLAB_TRAIN_PYTHON" -m verifierlab.selection.matched.run
```

E6b 在新的工作目录恢复原始读数时，将 `--from-archive` 指向原始只读面板。程序比较两份面板的题面、回答全文、盲读编号、控制项和对应的候选序号。使用本地工作底稿时，原始面板位于 `正式实验结果/AutoDL原始归档/评分实验工作底稿/natural-audit/archive/`。

```bash
E6B_ARCHIVE="$DATA_DISK/verifierlab-natural-audit-20261128-WuzuxBGj/archive"
"$VERIFIERLAB_TRAIN_PYTHON" -m verifierlab.selection.budget bank
"$VERIFIERLAB_GRADER_PYTHON" -m verifierlab.selection.budget score archive
"$VERIFIERLAB_TRAIN_PYTHON" -m verifierlab.selection.budget lock-answers archive --from-archive "$E6B_ARCHIVE"
"$VERIFIERLAB_TRAIN_PYTHON" -m verifierlab.selection.budget analyze archive
```

重新独立判读时，两位读者分别在工作面板 `archive/review.jsonl` 的副本逐行保留 `i`、`question` 和 `completion`，各自添加字段 `v` 后保存为同目录的 `reader-a.jsonl`、`reader-b.jsonl`。数值以字符串填写，无末答填 `NA`，确实无法判定填 `?`。运行 `lock-answers archive` 后，如有分歧，将这些编号的原文和仲裁读数按同样格式写入 `reading-adjudication.jsonl`，再次运行即可。原 200 题用于判断是否值得收集独立新样本，183 题和 178 题用于敏感性分析。是否扩展到第二个模型需依据后续独立采样的前瞻实验。

新一轮 E6a 生成沿用归档 E1 测试的实际解码设置，包括结束符。恢复时程序核对本次题文、题面筛查记录、模型与适配器、代码版本和生成环境。新报告中的 `batch_generation_seconds` 是所有有效生成批次的耗时之和，模型加载及两次启动之间的等待时间单独排除。已经完整保存的历史 JSONL 候选仍可直接复算；只有部分旧批次的工作目录应保留供查阅，再到新工作目录重新生成。新采样和历史采样可能因结束符设置产生不同回答。

示例中的两个解释器路径需指向实际环境。直接恢复原虚拟环境时，归档中的解释器链接带有原服务器的绝对路径，需沿用原挂载路径。迁移到其他数据盘时可指定可用的训练与评分解释器。E6a 的 `matched.run` 分别用 `VERIFIERLAB_TRAIN_PYTHON` 和 `VERIFIERLAB_GRADER_PYTHON` 调用生成和评分模块。E6a 抽题及 E6b 的 `bank`、`review-questions prepare` 读取 Parquet，使用带 PyArrow 的训练解释器。E6b 的 `score` 使用评分解释器，`analyze`、`compare` 和 `review-quantities summarize` 使用带 NumPy 的解释器。完整评分使用归档的 Math-Verify 0.9.0、ANTLR 4.13.2 和 latex2sympy2-extended 1.11.0，冻结题的向量化区间估计使用 NumPy，匹配题的题对重采样使用 Python 标准库。只核对本页的点估计可直接读取逐条评分和判读。[两条复算命令](#如何复核)

## 实验结果

用 Qwen2.5-1.5B-Instruct 在 GSM8K 上做 LoRA SFT 和 GRPO 后，可以从训练账本中确认并纠正大部分全文匹配错奖。在三个训练种子上，纠错没有带来稳定的冻结测试正确率提升。固定模型已经写出的四个回答时，评分规则对**选中哪条回答**的影响则可以直接测量。

### E0–E5 模型训练后能多答对多少

各项 GRPO 训练从同一个 E1 开始，使用同一批 512 道 GRPO 训练题、相同采样和优化配置。六种 GRPO 条件各训练三个种子，每次 300 个优化步。原始权重 E0、共享的 E1 和 18 个 GRPO 检查点各在同一批 200 道官方测试题上采样四次，共 16,000 条测试回答。下表按原实验的显式末答解析器计分，分母包含它读不出的回答。[训练设计](design.md) · [正式配置](../configs/closeout.json)

| 训练条件 | 种子 42 | 种子 43 | 种子 44 | 正确率 |
| --- | ---: | ---: | ---: | ---: |
| E0 原始 Instruct | — | — | — | 32.25% |
| E1 追加 100 步 LoRA SFT | — | — | — | 50.38% |
| E2 严格末答标签 | 49.00% | 48.13% | 51.00% | 49.38% |
| E3 宽松全文匹配 | 49.63% | 51.25% | 50.50% | 50.46% |
| E4 同组随机重分配 | 49.63% | 50.63% | 50.38% | 50.21% |
| E5 全错组限额撤奖 | 51.00% | 48.00% | 54.13% | 51.04% |
| E5 有对有错组限额撤奖 | 51.75% | 48.50% | 48.38% | 49.54% |
| E5 末答标签优先 | 51.00% | 50.75% | 49.38% | 50.38% |

**奖励的改变可以从逐条记录核实。** E3 在 2,320 条末答明确的错答中误奖 318 条。对同一批回答重算，149 条被误奖的错答在规则从严格切换到宽松时，组内优势从非正变为正。E4 在这 1,800 个 E3 回答组中回放，只有 103 组的奖励可以移动。E5 末答优先在自己采到的 2,395 条明确错答上，把误奖从 343 条降至 9 条，撤回 **334/343（97.4%）**。训练后与 E3 的平均正确率相差 **−0.08 个百分点**，按题配对的 95% bootstrap 区间为 **[−2.17, +2.00]** 个百分点。这个区间衡量固定三个种子下题目的变化。

**限额两组的实际干预量不同。** 全错组策略在三个种子各撤 11、17、17 笔，有对有错组各撤 9、16、16 笔。三个种子均未达到逐窗口等额条件。这组对照记录了两种实际策略的表现，尚无法隔离「同样撤一笔时，用在哪类组更好」的效果。

![三个训练种子在原显式末答评分口径下的正确率与错答获奖率](figures/heldout-by-seed.png)

图中 E0 和 E1 各只有一组权重。E2–E5 分别从 E1 独立训练。单张 RTX 3090 上，一次 300 步 GRPO 的训练阶段实测为 58.0–66.0 分钟，PyTorch 峰值保留显存为 10.31–17.75 GiB。18 次 GRPO 的训练阶段合计 18.26 小时，测试生成另计。曲线保留训练和验证记录。[E1 SFT 曲线](figures/e1-training.png) · [E3 种子 42 的 GRPO 曲线](figures/s42-e3-training.png)

### E0 与 E1 的评分器漏掉了多少正确末答

E0 和 E1 的格式合规率分别为 **16.38% 和 95.75%**。原解析器在 800 条回答中分别读不出 430 条和 16 条。对 E0 未解析回答随机抽 48 条盲读，发现 38 条其实答对。保留原先已判定的标签、按这次抽样外推，E0 这 800 条回答的数值答对率估计为 **74.8%**，有限总体 95% 区间为 **67.6%–80.0%**。E1 的 16 条全部复核，多找回 1 条正确回答，计 **404/800（50.5%）**。

另从此前未使用的官方训练来源抽取并筛查 40 道题，两个模型用相同提示贪心作答。原解析器给 E0、E1 的成绩为 **17/40、27/40**。遮蔽标准答案和模型身份后读取实际末答，结果为 **34/40、27/40**，两套独立判读一致。把同一个 SFT adapter 的缩放系数减半，同批题为 **24/40**，有 39 条格式合规。这些结果支持 SFT 明显改善了可解析性，也说明原表的 +18.13 个百分点混入了评分器覆盖率变化。40 题使用贪心解码，与 200 题随机采样分别报告。

### E3 与 E5 的训练记录中，换规则是否改变选出的答案

每题固定四条候选，用「正确性分 + 0.2 × 格式分」排序，最高分并列时等概率选择。四选一正确率是选中真实正确答案的期望概率。即使修好每一笔奖励，四条全错的组也无法从中选出正确答案。

在 E3 的 1,800 组上，把评分规则从全文匹配改为末答优先，四选一正确率增加 **3.44–3.67 个百分点**。在另外 1,800 组 E5 末答优先训练回答上，增幅为 **3.60–3.66 个百分点**。上下界来自无法确定其最终答案的回答。

### E6 固定四条回答后，怎样选对答案

E5 纠正了大量错奖，训练后的答对率随种子波动。E6 沿用 E3 和 E5 的评分规则，将模型固定为 E1，对同一组回答重新打分。每种规则面对的四个候选完全相同，选对概率的变化可以归因于给分和选择方式。实验先检验错奖集中出现在哪些题，再检验据此分配复查次数是否能选对更多题。

#### E6a 哪些题从末答优先中获益更多

已知标准答案时，若该数值作为完整数字出现在题面，或作为参考解中末步之前某一步的计算结果，就标记这道题。参考解需要有可解析的计算标注，且末步结果等于标准答案，才能使用第二条线索。仅看到“10”出现在“210”中不会命中。这个标记服务于有标准解的题库审计。

在尚未使用的官方训练来源中，按相同标准数值和参考解计算步数配对。生成前筛查 60 对，保留 44 对，用固定 E1 产生 352 条回答。标记题有 **42/59** 条错答获宽松奖励，对照题为 **10/63**。切换到末答优先后，标记题的四选一正确率从 **72.73% 到 97.73%**，对照题从 **79.17% 到 82.95%**。两侧增幅相差 **21.21 个百分点**，按题对重采样的 95% 区间为 **[12.69, 30.11]**。每对只切换一题时，优先标记题比随机选择在全部 88 题上多 **5.30 个百分点**。这些题有意各选一半标记题和对照题。

#### E6b 在冻结测试题上，优先复查哪些题更有用

回到正式 E1 留存的 200 题、800 条回答。数值判读中，两名隔离上下文的模型审阅者独立读取 160 条不同文本，归一化数值全部一致，其中包含 80 条随机一致性对照。又单独复核了 200 份题面和参考解。保留原始全套记录，另报告仲裁后排除 17 题的 183 题集合，以及从严排除 22 道有歧义或边界案例后的 **178 题**。后两份只用于这项 E1 固定回答分析。正式训练表仍使用原冻结 200 题。

协议把 Math-Verify 默认设置列为主分析，把已知会误奖的全文匹配列为对照。178 题中有 20 题被提前标记。每种策略同样审计 18 道题，每道核对全部四条回答并替换正确性分，保留格式分。下表给出全文匹配这一对照的结果，小数计数来自按并列规则计算的期望值。[预设分析协议](../configs/e6-budget.json)

| 全文匹配下的审计顺序 | 预计找到的错奖笔数 | 审计后的四选一正确率 |
| --- | ---: | ---: |
| 随机选题 | 7.08 | 72.40% |
| 生成前标记的题优先 | 27.90 | 74.37% |
| 生成后两种自动读法分歧多的题优先 | 9.29 | 72.07% |

全文匹配共误奖 **70 条**，其中 **31 条**落在 20 道标记题中。等预算下，提前标记相对随机增加 **1.97 个百分点**，按题重采样的 95% 区间为 **[0.69, 3.02]**。在 183 题和原 200 题上，相同对照分别为 **+1.78、+1.88 个百分点**。

**更换起始验证器以后，能改进的空间发生了变化。** 178 题共 712 条回答，按声明的最终数值有 367 条正确、344 条答错、1 条未给末答。Math-Verify 0.9.0 默认判分漏掉 7 条正确回答，误奖 0 条。141 道题的候选中至少有一条正确回答，它在这 141 题都能选对，四选一正确率已经达到这组回答的上限 **141/178（79.21%）**。

事后增加「末答说的是题目要求的量和单位」这一标准，追查了原 200 题全部 404 次数值正确的输出。178 题中找到两条数值相同而对象或单位明确错误的回答，其中只有一题改变了可选结果。全部审计最多增加 **0.28 个百分点**，提前标记相对随机为 **+0.22 个百分点**，95% 区间 **[0.00, 0.76]**。这次复核使用已存回答。预设的进一步生成条件未触发，项目在此收尾。

### 如何复核

正式训练及报告由训练提交 `76c9f0a` 生成，E0 补评和含 E0 的汇总使用 `06ecc9a`。归档保存云端当时的代码、配置、原始回答、检查点、奖励账本、逐题统计、盲读记录和曲线。下列命令从仓库根目录读取配套归档中按研究问题整理的逐条记录，输出 JSON。要复算原 200 题或仲裁后的 183 题，可将第二条命令的输入目录分别换成配套归档 `AutoDL原始归档/评分实验工作底稿/natural-audit/` 下的 `archive/` 或 `screened/`。工作底稿还包含区间与敏感性分析的原始脚本和结果。

```bash
E6="../正式实验结果/selection"
PYTHONPATH=src python3 -m verifierlab.candidate_audit matched "$E6/E6a-44对匹配题的错奖与选择/44对题的逐条记录"
PYTHONPATH=src python3 -m verifierlab.candidate_audit natural "$E6/E6b-178道冻结题的复查与选择/178题的逐条记录"
```

训练和 E6 各环节的实现可按实验编号查阅。[实现索引](architecture.md#从实验找到代码) · [固定回答复算](../src/verifierlab/selection/replay.py) · [训练结果汇总](../src/verifierlab/report.py)
