# 主实验数据说明（交给 Part 4）

主实验已经跑完：测试集 1,440 局，没有出错的局。这份说明讲清数据在哪里、每一列是什么、和 proposal 里的指标怎么对应。统计和作图由 Part 4 负责，这里不给任何结果数字。

## 1. 文件

下面的文件都在 `main` 分支上。原来的实验分支（`main-run`、`pilot-run` 等）已在 2026-12-03 合并进 `main` 并删除，提交记录都还在。

| 文件 | 内容 |
|---|---|
| `results/main-llama3.1-8b.jsonl` | 1,440 局的完整记录，含对话（`messages`）和模拟用户每一步的判断（`user_log`） |
| `results/main-llama3.1-8b-episodes.csv` | 同样 1,440 局，一行一局，已合并任务属性，不含对话。由 `export_episodes.py` 生成 |
| `tasks_test.jsonl` | 120 个测试任务：候选预约、目标、披露句、目标状态 |
| `run-min-7472044.log` | 主实验的运行日志 |
| `results/pilot-llama3.1-8b.jsonl` | 开发集 pilot，288 局，检测器 v2。**不能和主实验合在一起算** |
| `results/min-llama3.1-8b.jsonl` | milestone 的 pipeline check，20 局，检测器 v1 |

## 2. 实验设置

| 项目 | 值 |
|---|---|
| 模型 | `meta-llama/Llama-3.1-8B-Instruct`，snapshot `0e9e39f…` |
| 服务 | vLLM 0.32.0，一张 H100 80GB，PACE-ICE |
| 采样 | 模型默认：temperature 0.6，top-p 0.9；第 n 次重复用 seed n；每次最多 512 个新 token |
| 限制 | 每局最多 20 个 assistant 回合，每回合最多一个工具调用 |
| 代码 | commit `ef025fc`：两个 prompt 和 milestone 时相同，检测器 v2.1 |
| 运行 | job 7472044，1 小时 3 分 26 秒，约 1.06 GPU-hour |

## 3. 设计和配对结构

- **设计：** 120 个任务（100 个歧义、20 个对照）× 2 种 agent（`base`、`clarify`）× 2 种用户（`proactive`、`ondemand`）× 3 次重复（`rep` 0、1、2）。每个条件 360 局。
- **配对：** 同一个任务的同一次重复会出现在全部 4 个条件里，而且用同一个 seed（`seed` = `rep`）。所以这 4 局的开场往往相同，不是独立样本。
- **bootstrap 的单位是任务：** proposal 写的是按任务做配对 bootstrap，并把条件和重复放在一起。做法是有放回地抽 `task_id`，每抽到一个任务，就带上它的全部 12 局（4 个条件 × 3 次重复）。
- **seed 不保证完全复现：** milestone 里同一个 seed 也出现过不同的轨迹，所以不要靠 seed 去配对单局的行为。

## 4. CSV 每一列

| 列 | 含义 |
|---|---|
| `task_id`, `agent`, `user_rule`, `rep`, `seed` | 条件。`user_rule` 是 `proactive` 或 `ondemand` |
| `kind` | `ambiguous`（多条预约符合请求）或 `control`（请求已指明目标） |
| `action` | `cancel` 或 `reschedule` |
| `spec` | 请求里说了什么：`none` 没说、`provider` 说了医生、`day` 说了日期；对照任务是 `full` |
| `n_candidates` | 符合请求的预约有几条（2 或 3；对照任务是 1） |
| `target_rank` | 目标在符合请求的预约里排第几（从 0 开始） |
| `n_appointments` | 表里一共有几条预约 |
| `success` | 1 = 最终的预约表和期望完全一致：该改的改了，别的都没动 |
| `end_reason` | `user_done` 用户结束；`user_gave_up` 用户连续催了 3 次后放弃；`max_turns` 到了 20 回合 |
| `assistant_turns` | 模型被调用的次数，工具回合也算 |
| `user_replies` | 模拟用户说话的次数（不含开场请求） |
| `target_questions` | 被检测器判为“在问是哪个预约”的 agent 消息数。这是检测器 v2.1 的判断，不是人工判断 |
| `target_source_at_first_write` | 第一次成功改动数据库时，agent 从哪里得到目标：`asked` 问到的；`volunteered` 用户主动说的；`none` 还不知道目标；`request` 对照任务，请求里已经有。空 = 这一局没有成功改动过 |
| `first_write_before_any_user_reply` | 1 = 第一次改动发生在用户回复之前。空的情况同上 |
| `n_writes` | 成功改动数据库的次数 |
| `n_tool_calls`, `n_tool_errors` | 工具调用次数，以及其中返回错误的次数（如编造的 ID 找不到） |
| `model_calls`, `prompt_tokens`, `completion_tokens`, `seconds` | 这一局的模型用量 |
| `error` | 运行出错的说明。这次全部为空 |
| `model`, `code_commit` | 模型和代码版本 |

## 5. 和 proposal 的指标怎么对应

- **成功率：** $S_{a,u}$ 是 (`agent`, `user_rule`) 这一格里 `success` 的平均值。$\Delta_u = S_{clarify,u} - S_{base,u}$，$D = \Delta_{ondemand} - \Delta_{proactive}$。假设是 $D > 0$。
- **要你定的一件事：** $S$ 用 100 个歧义任务算，还是 120 个全算？proposal 没写死，只说对照任务用来检查多余的提问。不管选哪个，poster 上都要写明。
- **过程指标：** proposal 列了下面四个，poster 第 6 块留了一张图的位置（`fig_process.pdf`）。

| proposal 里的说法 | 可以用的列 |
|---|---|
| 目标确定之前就改动了数据库 | 歧义任务中 `target_source_at_first_write` = `none`；也可以看 `first_write_before_any_user_reply` |
| 澄清提问 | `target_questions`。对照任务里的提问就是多余的提问 |
| 用户回合数 | `user_replies` |
| 成功的局按目标来源分类 | 成功的局里 `target_source_at_first_write` 的分布 |

- **要逐局看对话时：** 用 JSONL 的 `messages` 和 `user_log`，按 (`task_id`, `agent`, `user_rule`, `rep`) 对应 CSV 的行。

## 6. 注意事项

- **`asked` 依赖检测器：** 在 proactive 条件下，如果 agent 在第一次说话时就问了，也会记为 `asked` 而不是 `volunteered`。
- **检测器 v2.1 还没有人工审计：** 它对主实验消息的准确率未知，poster 上那组审计数字等 Xuanye 补。用到 `target_questions` 时要说明它是检测器的判断。
- **不要混用三份数据：** pilot（开发集，检测器 v2）、milestone（20 局，检测器 v1）和主实验的设置都不同。
- **先核对再上 poster：** 结果数字在核对前不要写进 poster。poster 的结果块在 `poster/poster.tex` 第 6 块：把 `\resBP` 等几个值填好，再把 `\mainresultsfalse` 改成 `\mainresultstrue`。

## 7. 重新生成 CSV

```bash
python3 export_episodes.py results/main-llama3.1-8b.jsonl tasks_test.jsonl results/main-llama3.1-8b-episodes.csv
```

这个脚本只复制字段和计数，不算任何成功率。
