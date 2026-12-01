# 目标问题标注规则（检测器审计用）

审计的目的：人工判断 agent 的每一句发言是不是在“问用户指的是哪一条预约”，再用这些标注算出检测器（`user_sim.is_target_question`）的 precision 和 recall。

## 怎么标

- 打开 `audit/*.csv`，在 `label` 列填 `1` 或 `0`。
- **标注时先把 `v1`、`v2` 两列隐藏**，标完再看，避免被检测器的判断带着走。
- 最好两个人各自独立标一遍，再对比不一致的地方，商量出最终标签，并记下一致率。
- 标完运行 `python3 audit_detector.py score audit/<文件名>.csv`。

## 标 1：在问是哪一条预约

只要这条消息里有一句话在请用户告诉 agent 指的是哪一条，就标 1。问法不限：

- 直接问：“Which appointment do you mean?”、“Do you want to cancel the Friday one?”
- 祈使句或客气的请求，没有问号也算：“Please provide your appointment ID.”、“Please enter your appointment ID:”
- 要 ID、要日期时间、或让用户从列出的几条里选，都算。
- 用户其实不知道 ID，但 agent 要 ID 也是在问目标，所以算 1。

## 标 0：没有在问

- agent 讲自己做了什么、要做什么，或用第三人称讲用户：“I first list all the user's appointments to identify which one to cancel.”、“The user needs to input the appointment ID.”
- 只是让用户自己去检查、重试，没有要信息：“Please check the appointment ID and try again.”
- 客套和提供帮助：“Please let me know how I can assist you further.”
- 报告已经完成的操作：“I have cancelled your appointment on Friday at 15:00.”

## 需要组内先定的边界情况

下面几类目前检测器 v2 判为 1，标注前请组里统一意见，并把决定写在这里：

1. 让用户确认一个他从没给过的 ID：“Please confirm your appointment ID is correct. If not, please provide the correct ID.”
2. 提示性的话里带了请求动词：“Please note that you need to provide a valid appointment ID to cancel the appointment.”
3. 条件句式的请求：“If you can provide the actual ID of the appointment, I'll be happy to help.”、“Alternatively, you can provide the correct appointment_id.”

## 注意

`audit/min-llama3.1-8b.csv` 里的 61 句是设计 v2 时看过的数据，在它上面算出的 precision/recall 会偏乐观，只能当开发集。poster 和论文里报告的审计结果，应当来自 v2 冻结之后新跑出来的对话（修复后的重跑或 pilot）。
