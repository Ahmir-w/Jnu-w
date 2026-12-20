# FedMR: Federated Memory Refinement for Resource-Constrained On-Device LLM Inference

This is the modular edition of `VLDB-R3-15-FedMR-v2.py`. Run all commands from `Jnu-w-main/FedMR-2026/`. Edit `src/fedmr_2026/config.py` before running. The default experiment reports nine perplexity scores in the original order. Data, model weights and credentials are external.

本项目按参考仓库拆分了用户提供的 V2 脚本。算法、默认网关、数据划分方式与场景编号沿用该文件。只需修改一处配置并启动主脚本。下文所有路径以解压后的 `FedMR-2026/` 为基准。

## Requirements · 环境准备

建议 Linux、Python 3.10 或 3.11。安装匹配硬件的 PyTorch 后执行以下命令。Jetson 请使用与本机 JetPack 匹配的 PyTorch。

```bash
cd Jnu-w-main/FedMR-2026
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 scripts/test_federated_privacy.py
```

若已在系统环境安装专用 PyTorch，请在能导入该版本的环境中安装其余依赖。测试脚本不访问推理网关，不读取真实数据。它检查参数差量形状、裁剪与噪声以及缓存更新的加权聚合。通过测试不代表获得正式差分隐私保证。

### Gateway and encoder · 网关与编码器

- `DEFAULT_BASE_URL` 沿用源文件的 `http://219.222.20.79:30578`。默认四个逻辑客户端共用一个网关。每端独立维护本地记忆和策略，聚合的是评分器参数差量。后端副本分配由网关控制，四个逻辑客户端不保证分别固定到四个模型进程。
- 推理接口需提供 `GET /v1/models`、`POST /tokenize`，以及能返回目标词元编号和概率的 `POST /completion` 或 `POST /v1/completions`。仅有聊天接口不足以计算这里的困惑度。若模型列表存在歧义，请将 `CONFIG["model"]` 设置为服务返回的模型标识。认证密钥由环境变量 `FEDMR_API_KEY` 读取。
- 推理服务会收到文本或上下文词元。默认地址使用明文 HTTP，请在可信环境中使用。公开分享项目前请检查网关地址和本机路径。
- 默认 `fed_backbone=None`。记忆与查询向量通过本地 MPNet 计算，无须本地大模型权重。程序采用离线加载。请预先准备 `models/all-mpnet-base-v2/` 或将 `MPNET_DIR` 改为现有模型目录。若要提取本地因果模型隐藏状态，请设置 `fed_backbone` 并确认它与网关模型的权重版本、词表和起始词元一致。
- 首次运行可把 `check_api` 设为 `True` 并执行主脚本。出现 `[API PASS]` 后改回 `False`。此检查只验证推理接口，不检查本地向量模型或数据文件。

## Project Structure · 目录与职责

```text
FedMR-2026/
├── README.md
├── requirements.txt
├── scripts/
│   ├── run_experiment.py           主入口和随机种子
│   ├── run_natural_science.sh      自然科学数据集启动器
│   ├── federated_round.py          共享目录聚合服务
│   └── test_federated_privacy.py   离线单元测试
└── src/fedmr_2026/
    ├── __init__.py                 包版本
    ├── config.py                   目录、网关与实验超参数
    ├── experiment.py               配置校验、记忆构建和九场景汇总
    ├── llm_client.py               分词、原生概率、模型发现与向量编码
    ├── builder.py                  数据划分、记忆构建与断点恢复
    ├── memory.py                   记忆单元、记忆库与词元位置
    ├── models.py                   策略、预测器、隐藏状态与记忆网络
    ├── federated.py                本地训练、参数扰动、聚合与通信
    ├── feedback.py                 近期频率、局部评分与效用反馈
    ├── state.py                    设备状态、资源采样与指标输出
    ├── reward.py                   成本、延迟反馈与回合奖励
    ├── selection.py                三种筛选模式与检索索引
    ├── inference.py                近邻概率及独立测试
    ├── training.py                 客户端分片、策略训练和持续交互
    ├── baselines.py                合并压缩与参数化记忆基线
    ├── system.py                   各场景的数据流和运行调度
    └── plots.py                    从训练记录生成奖励与成本曲线
```

## Dataset · 数据准备

默认读取三个独立文件。将 `DATA` 指向类别目录，目录内应有下列结构。压缩包不含数据集。

```text
/home/WangZP/DaiMa/kdd2026-dataset/dataset_category/Arts_and_Entertainment/
├── train/data.jsonl
├── validation/data.jsonl
└── test/data.jsonl
```

每行一条 UTF-8 编码的完整对话。不要在文件最外层包数组。例子如下。

```json
{"conversation_id":"example-01","category":"Arts and Entertainment","conversation":[{"human":"What is a sonnet?","assistant":"A sonnet is a fourteen-line poem."}]}
```

训练文件用于构建本地历史，验证文件用于反馈窗口与场景九的融合权重选择，测试文件只用于最终评估。已有三份文件时按原样使用，不自动重分。若只有一个完整文件，将 `dataset` 设为该文件路径，并同时将 `train_file`、`validation_file`、`eval_file` 设为 `None`。程序按输入顺序在 70% 和 79% 处取整切分，不打乱，不写出新文件。跨集合的规范化对话重复会报错。请预先处理重复内容，不能只修改对话编号。

## Execution Order · 执行顺序

1. 读取配置，检查数据、设备数与成本上限，发现网关模型。
2. 逐条构建上下文和目标词元对，保存向量、原生概率及属性。训练检查点保存在本地 SQLite 文件中。
3. 分配各端历史与验证窗口。单机实际客户端数受可用训练和验证对话数量限制。
4. 按下表顺序运行。场景八通过本地评分、参数裁剪和扰动、联邦聚合、三模式筛选及延迟反馈训练策略。独立测试关闭目标反馈更新。
5. 汇总每种方法的困惑度。需要绘图时单独运行绘图脚本。

| 编号 | 输出方法 | 内部标识 |
|---|---|---|
| 1 | 无外部知识库增强 | pure |
| 2 | 整个外部数据库 | full |
| 3 | 离线选择最优子集 | offline |
| 4 | 在线即时选择 | online-immediate |
| 5 | 在线批量选择 | online-batch |
| 6 | 随机选取 | random |
| 7 | 启发式合并压缩 | merge |
| 8 | 联邦协同 | FedMR |
| 9 | MLPM | mlpm |

## Running · 运行方式

默认入口不接受命令行实验参数。按原脚本习惯，所有实验配置集中在 `src/fedmr_2026/config.py`。准备好数据与模型后，后台运行只需一条命令。

```bash
nohup python3 -u scripts/run_experiment.py > fedmr.log 2>&1 &
```

查看进度可执行 `tail -f fedmr.log`。每次使用上述命令都会覆盖旧日志，指标文件则采用追加模式。独立复现实验建议更换日志名和指标文件名。

| 配置项 | 默认值 | 调整方式 |
|---|---|---|
| fed_only / continual | False / False | 默认九场景。仅场景八时将 fed_only 设为 True |
| fed_devices / policy_epochs | 4 / 4 | 逻辑设备数与训练回合数 |
| max_memory_units / subset_size | 100000 / 15000 | 每端历史容量和活跃上限，前者须大于等于后者 |
| fed_budget / feedback_delay | 30 / 1 | 单次综合成本上限和延迟步数 |
| recent_seconds / fusion | 86400 / 0.5 | 近期频率衰减时间与近邻分布权重 |
| K / TEMP / MU / Z | 100 / 0.05 / 0.4 / 10 | 近邻数、温度、全局评分权重、离线迭代上限 |
| answer_limit | 0 | 使用完整回答，设为 15 可限制每轮回答的目标词元数 |
| mlpm_backbone / mlpm_layer | None / None | 场景九可指定单独的本地模型与层号 |
| sample_ms / fed_watts | 50 / 10 | 采样间隔毫秒数及缺少传感器时的估算功率 |
| power_mw / state_trace | None / None | 毫瓦读数文件或按设备编号记录的状态轨迹 |
| metrics / memory_checkpoint | fedmr_metrics.jsonl / None | 指标文件和可选的检查点路径 |

### Natural Science

确保 `DATA` 的同级目录 `Natural_Science` 有相同的三份数据。保持默认九场景模式，以下启动器仅覆盖数据和指标路径。

```bash
nohup sh scripts/run_natural_science.sh > natural_science.log 2>&1 &
```

### Distributed and continual modes · 可选模式

统一推理网关与联邦参数聚合服务是两个独立组件。默认单机实验不需要启动聚合脚本。

多机运行时各端设置相同的 `exchange`，指向全新、可信、可原子重命名文件的共享目录。保持 `fed_devices`、`policy_epochs`、模型和特征维度一致。先在服务端运行 `python3 scripts/federated_round.py`。客户端设置 `server=False` 和不同的 `edge_id`，四端分别为 0、1、2、3。各端使用独立数据分片与本地日志，分别启动主脚本。此模式仅运行场景八。首次注册默认等待 86400 秒，单轮等待 600 秒，超时设备有历史更新时复用缓存。重跑要换新共享目录。

持续交互仅支持单机。设定 `continual=True` 和独立的 `online_file`，保持 `exchange=None`。文件按行追加完整对话，`follow=True` 时在文件末尾等待新数据。该模式不输出九场景对比结果。

## Outputs · 输出解读

- `fedmr.log` 记录执行过程与最终九项 PPL，保留四位小数。先对每轮回答的目标词元计算困惑度，再按轮和对话平均。比较实验时保持测试划分和回答长度一致。
- `fedmr_metrics.jsonl` 每行一条事件。按 `stage` 区分 split、train、round、server、test、result 和 online。查询最终分数请筛选 result。训练中的 delta_ppl 表示质量变化，不是最终测试分数。
- `.vldb-r3-15-memory-*.sqlite3` 是自动生成的本地训练检查点。变更模型权重、数据或编码器后，使用独立的新检查点，避免复用旧向量。
- 以下命令从含有 train 事件的日志绘制每端奖励和成本。使用单次实验的指标文件，避免把追加的多次运行误读为一条训练曲线。

```bash
python3 src/fedmr_2026/plots.py fedmr_metrics.jsonl reward_cost.png
```

## Notes · 常见问题

| 现象 | 排查方式 |
|---|---|
| 找不到本地向量模型 | 检查 MPNET_DIR 与完整模型文件；程序默认离线，不自动下载 |
| 无法获得目标概率 | 检查网关是否返回词元编号及原始概率，是否截断输入 |
| 找不到验证集 | 使用三文件模式时 validation 必填，不能将测试文件复用作验证 |
| 恢复时配置指纹不匹配 | 指定新的 memory_checkpoint，保留旧文件以便审计 |
| 没有训练曲线 | 使用场景八产生的 train 记录，检查 metrics 是否为空 |
| 能耗或通信数据偏离实测 | 固定功率是估算，进程 RSS 不含外部推理服务，参数和文件字节数不包含全部网络协议开销 |

