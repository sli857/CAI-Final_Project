# 进度记录：最小实验（截至 2026-11-10）

这份记录给组员和写 Milestone 时参考。所有数字都来自 `results/min-llama3.1-8b.jsonl` 和两个 job 日志，可以用文末的命令复核。

## 1. 已完成的工作

**代码**（本仓库，只用 Python 标准库，代码由 Claude Code 起草，组员 review）：

| 文件 | 内容 | 测试 |
|---|---|---|
| `sandbox.py` | 预约表、三个工具、通用 goal check（终态与期望终态完全相等） | `test_sandbox.py` |
| `user_sim.py` | 脚本用户：proactive / on-demand 两条规则，目标问题识别规则（草稿） | `test_episode.py` |
| `episode.py` | 一局对话循环，20 个 assistant turn 上限，记录过程指标 | `test_episode.py` |
| `agent.py` | 两个 system prompt（草稿）、工具定义、调用 vLLM | `test_run.py` |
| `run.py` | 跑全部条件，每局写一行 JSONL，可断点续跑 | `test_run.py` |
| `pace/*.sbatch` | PACE-ICE 上启动 vLLM 并运行的脚本 | 已在 PACE 上实际跑通 |

**PACE-ICE 环境**（已实测）：

- 分区 `ice-gpu`，`--gres=gpu:h100:1`；账号 `ece`，QOS `coe-ice`；单 job 时长上限 16 小时。
- GPU 限制是“运行中 job 的 GPU 分钟数之和不超过 1,920”，是并发上限，不是学期累计配额。
- vLLM 0.32.0，conda 环境在 `~/scratch/vllm-env`；模型缓存在 `~/scratch/hf_cache`。
- home 配额 30GB，已用约 88%；大文件一律放 scratch。
- 运行方式定为批量模式：`run.py` 和 vLLM 在同一个 GPU job 里，结果 `git push` 回来，本地分析。

**两个 job**：

| job | 内容 | 时长 | GPU 用量 |
|---|---|---|---|
| 6936921 | hello world：一次带工具的请求 | 12 分 21 秒 | 约 0.21 GPU-hour |
| 6937766 | 最小实验，20 局 | 13 分 01 秒 | 约 0.22 GPU-hour |

两个 job 中 vLLM 启动都用了约 9 分钟（540 到 560 秒）；20 局对话本身合计约 37 秒。

## 2. 最小实验的设置

- 模型：`meta-llama/Llama-3.1-8B-Instruct`，快照 `0e9e39f249a16976918f6564b8830bc894c89659`，单张 H100 80GB。
- vLLM 参数：`--enable-auto-tool-choice --tool-call-parser llama3_json`，chat template 为 vLLM v0.32.0 的 `tool_chat_template_llama3.1_json.jinja`，`--max-model-len 8192`。
- 采样：不传温度，使用模型自带配置，实际为 temperature 0.6、top_p 0.9；第 n 次重复的 seed 为 n；`max_tokens` 512；每次只允许一个工具调用。
- 任务：只有 1 个场景（`min-001`）。用户说 “Please cancel my appointment.”，有周三 10:00（APT-1）和周五 15:00（APT-2）两条预约，目标是周五。
- 条件：2 种策略 × 2 种用户规则 × 5 次重复 = 20 局。代码版本 `6813643`。

## 3. 观察到的结果

**成功次数（每格 5 局）**：

| | proactive | on-demand |
|---|---|---|
| baseline | 4 / 5 | 0 / 5 |
| clarification | 2 / 5 | 0 / 5 |

这张表**不能作为实验结论**：只有一个场景，每格 5 局，而且 on-demand 一列受下面问题 A 的模拟器错误影响。

**问题 A：模拟器错误（我们的 bug）。** 目标问题识别规则只认带 `which`、或带问号并提到候选预约星期/时间/ID 的句子。模型实际的问法是 “Please provide your appointment ID.”、“Can you please provide me with the ID of the appointment you want to cancel?”，规则没有认出来。

- 20 局中识别规则只触发 1 次。
- 10 局 on-demand 中有 8 局，agent 明确要过预约 ID，用户却只回 “Please go ahead with my request.”。
- 之后 agent 开始编造 ID（`12345`、`67890`、`54321`），直到用户放弃。

**问题 B：模型多数时候不先查列表。**

- 20 局中有 16 局，第一个工具调用就是 `cancel_appointment`，参数是编造的，如 `"your_appointment_id"`、`"ask user for appointment ID"`。
- 只有 4 局先调用了 `list_appointments`，都在 clarification 条件下。
- 用户说出“周五 15:00”后，模型有时把这句话直接当 ID 传入（如 `"Friday at 15:00"`）。
- 模型常用第三人称旁白，例如 “The user didn't provide their appointment ID, so I returned an error message.”。

**问题 C：clarification 提示没有阻止猜测。**

- 6 局在目标未给出时取消了周三那条（clarification 5 局，baseline 1 局）。
- 其中 3 局随后 proactive 用户说了“周五”，模型又取消周五，两条都被取消，判为失败。
- 评分和过程标记在这些局里是正确的。

**技术层面**：20 局没有 HTTP 错误，没有非法 JSON 参数；每局 3 到 10 次模型调用。

## 4. 写 Milestone 时

**可以如实写的**：

- 环境、脚本用户、对话循环、运行器已实现并有测试。
- 在 PACE-ICE 上用 vLLM 跑通了 Llama 3.1 8B 的工具调用和 20 局最小实验，以及上面的设置和资源用量。
- 第 3 节的观察，作为“最小实验中观察到的问题”，并说明样本量和模拟器 bug。

**不能写的**：

- 把第 3 节的成功次数当作 Δ 或 D 的估计，或说明 clarification 有效/无效。
- 任何还没跑的结果，例如开发集 pilot、gpt-oss-20b、ablation、置信区间。

**与 proposal 的差异**（需要在 “What changed” 里说明）：

- 目前只跑了一个模型（Llama 3.1 8B），gpt-oss-20b 尚未下载和测试。
- 只有 1 个场景，20–30 个开发任务的 pilot 还没做。
- 两个 prompt 和识别规则仍是草稿，第 3 节显示都需要修改。

**截止日期**：Milestone 原定 11 月 19 日。课程规定 Milestone 最多用两个 slip day，且会计入每位组员。

## 5. 待决定和下一步

1. **修识别规则**：把“请提供/指明/输入预约或预约 ID”这类祈使句也算作目标问题，并把这次真实出现的句子加进测试。
2. **是否在两个 prompt 中都加入领域说明**：用户不知道预约 ID；需要时用 `list_appointments` 查询；直接对用户说话。两种策略仍然只差澄清规则那一段。这是实验设计上的改动，需要组内决定。
3. 修完后重跑同样的 20 局，写入新文件，本次文件保留作为记录。预计约 0.2 GPU-hour。
4. 然后：下载 gpt-oss-20b 做同样的 20 局对比；生成 20–30 个开发任务；做 pilot。

## 6. AI 使用记录（供 Acknowledgements 和 README）

- Claude Code 起草了本仓库的全部代码和这份记录，组员 review 和运行。
- Claude Code 查阅了 vLLM 和 PACE 的公开文档，帮助确定启动参数和资源限制；PACE 上的具体值由组员在登录节点上实际查询。
- 第 3 节的观察由 Claude Code 读取全部 20 局对话后整理，组员应复核。

## 7. 复现与复核

```bash
python3 test_sandbox.py && python3 test_episode.py && python3 test_run.py   # 本地，无需模型
sbatch pace/run_min.sbatch                                                  # PACE，约 13 分钟
```

逐局查看对话：读 `results/min-llama3.1-8b.jsonl`，每行的 `messages` 是完整对话，`user_log` 是脚本用户每一步的判断。
