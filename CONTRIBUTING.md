# 开发与验证

本地负责代码阅读、静态检查和审阅，模型与实验分析在 Ubuntu + CUDA 主机运行。服务器复用固定依赖和缓存，使用确认过的 Git 提交，运行产物放在持久数据盘。[环境依赖](requirements/README.md) · [实验手册](docs/experiment.md)

## 修改实验

- [configs/](configs/) 中，`sources*.json`、`data.yaml`、`sft.yaml`、`grpo.yaml` 和 `evaluation.yaml` 定义共用的模型、数据、训练与评测设置。E2–E5 共用一份 GRPO 配置，由训练阶段选择奖励回调。`gsm8k_test_audit.json` 和 `weak_audit.json` 分别定义测试题排除名单和宽松奖励审计阈值。
- 实验专用配置与通用配置同层。正式分片合并收尾配置中的训练题排除项和随机题池的筛查排除项。随机题池按原始抽中顺序保留通过筛查的题。`repair-*.json` 也保存历史在线实验的题目、配额和末答复核记录。[正式复跑配置](configs/closeout.json) · [随机抽样与筛查](configs/repair-random-panel.json) · [历史 E5 配置](configs/repair-e5-online.json)
- 调整训练时，核对 E1 初始化、LoRA 配置、数据分片、步数、生成设置和实际奖励回调。改验证器时，检查训练和离线评分是否共用同一规则。实验步骤和 CLI 参数由[复现计划](src/verifierlab/reproduce.py)统一维护。
- 使用冻结样本 ID 配对分析。比较 E0 和 E1 时核对原始权重、冻结分片和实际采样设置，比较限额策略时核对实际撤奖数与窗口。续训时保留原运行目录、checkpoint 和 `run.json`，审计按实际载入的步数接续账本。整理报告时保留测试回答、训练账本和检查点的对应关系。不同执行提交产生的结果应附各自的运行记录，包括中断、方向相反或未达到配额的结果。[续训与报告说明](docs/experiment.md#复现当前实验)

## 检查与提交

正式训练、盲读复核、固定四个候选中的选择分别报告。引用数值时写明题集、分母、评分规则与采样设置。保留原执行代码和原始判读，后续排除的问题用独立题目清单记录。仓库内发布研究脚本、汇总和有代表性的图，配套归档保存可逐条核对的原始记录及实际执行的脚本版本。[冻结结果](docs/results/final.md) · [固定回答复算](src/verifierlab/candidate_audit.py) · [研究源码索引](research/README.md)

先查 `git status --short`、`git diff --check`、Python 语法、配置和文档链接。需运行测试时先取得授权，优先使用现有的唯一测试文件 [test_verifierlab.py](tests/test_verifierlab.py)。GPU 复跑按实验手册执行完整分片和步数。

暂存明确的变更范围，复查暂存差异和忽略规则。提交与推送分别按授权执行，推送后核对远端和本地提交一致。模型、数据、原始输出、凭据及本地指导材料不纳入仓库。协作约定见 [AGENTS.md](AGENTS.md)。
