# 客服智能助理参考实现（`customer_service/`）

基于 Pydantic AI 公共 API 构建的客服助理，用一套**完全离线、确定性**的 300 个问答场景
把上线后暴露的五类问题逐条钉死，并附带开销与长会话内存门禁。所有验证都用脚本化
`FunctionModel` 和进程内后端，不依赖网络、API Key 或真实支付系统。

## 验收命令

在仓库根目录 `/home/feedback/feedback/uidreczz28ji9jOonKk` 下：

```bash
# 1) 完整契约 + 开销 + 内存门禁（约 15 秒，退出码 0 即全部通过）
.venv/bin/python -m customer_service.benchmark

# 2) 仓库 pytest 风格的回归测试（11 个测试，内含同样的 300 场景与门禁）
.venv/bin/pytest tests/customer_service -q

# 或使用 uv（会复用同一 .venv 与锁文件）
uv run python -m customer_service.benchmark
uv run pytest tests/customer_service -q
```

最近一次本机结果（WSL2 / Python 3.13，与其它并行任务同机）：

- 300/300 契约场景通过，退出码 0；
- 单轮问答额外开销：复用同一个 `Agent` 时中位数约 2.3 ms、p95 约 3.1 ms
  （目标 ≤ 20 ms，验收线 p95 ≤ 35 ms；每次重建 `Agent`+工具 schema 的朴素写法中位数约 7 ms）；
- 20 轮长会话：第 1 轮的工单号/退款渠道在第 20 轮仍被模型读到并回答正确；
  会话保留结构约 28→32 KiB（稳态增长 4.2 KiB），进程 RSS 比值约 1.014（上限 1.15）。

JSON 明细（每个场景的违规项与指标、每个门禁的数值）写到
`artifacts/customer_service_report.json`。

## 需求与实现的对应

| 上线问题 / 验收要求 | 实现位置 | 保证机制与断言 |
| --- | --- | --- |
| 参数格式错误时只重试该步骤，不重跑整个对话、费用不翻三倍 | `tools.py` 的严格参数约束；`assistant.py` 的 `retries={'tools': 2, 'output': 2}`；`scenarios.py` 的 `recover_bad_args`（90 例） | 错误参数在工具步骤的 Pydantic 校验处失败，框架生成 `ToolReturnPart(outcome='retried')` 反馈并在**同一次 `agent.run`** 内继续；历史只追加。断言早先的 `get_order` 只执行 1 次、合法退款工具体只执行 1 次、原始用户提示在历史中只出现 1 次、模型请求数恰为 `坏参数次数 + 3` |
| 同一轮连调两个工具，第二个拿不到第一个的结果 | `chain.py` 的 `ChainLedger`；`tools.py` 中 `request_refund` 以 `Tool(..., sequential=True)` 注册；`scenarios.py` 的 `happy_multi`（100 例，跨步骤链式）与 `happy_batch`（30 例，单响应并发发射） | 跨步骤链路由 agent 循环把前一个工具结果送回模型；同响应共发的依赖调用用屏障工具保证 `get_order` 段先完成，下游从台账读取快照并回写 `chain_verified=True`。断言执行顺序事件、台账顺序 `['get_order', 'request_refund']`、退款金额与可退金额一致 |
| 超时/取消后后台继续跑、费用照计 | `assistant.py` 透传 `CancellationToken`；`scenarios.py` 的 30 个取消用例（模型阻塞 12、工具内门禁 12、看门狗超时 6）；`services.py` 的 `refund_gate` | 取消经框架取消驱动任务，连带取消模型等待与在途工具任务并 drain。断言取消后模型请求数恒为 1、阻塞协程收到 `CancelledError`、门禁释放后退款仍为 0 提交、无任何后端副作用 |
| 十几轮后上下文被截断、忘记早期事实；20 轮内存随轮数线性增长 | `memory.py` 的 `ConversationMemory`（事实台账 + 有界滚动摘要 + 最近消息窗口折叠）；`assistant.py` 的动态 `instructions` 注入快照；`benchmark.py` 的 `run_memory_gate`；`scenarios.py` 的 20 个 `long_memory_recall` | 超过 24 条消息时按完整“用户轮”折叠最旧单元到摘要并抽取事实；早期 `CS-7788`/退款渠道保存在台账并每轮注入 `AgentInfo.instructions`。断言第 20 轮回忆正确、工作历史有界、会话结构稳态增长 ≤ 128 KiB、RSS 增长 ≤ 15% |
| 重试用尽后必须给出明确结论，不能静默返回空 | `assistant.py` 的 `run_turn_conclusion()` 捕获 `UnexpectedModelBehavior`/`ToolFailedError`，`_exhausted_outcome()` 生成非空中文结论并创建人工工单；`scenarios.py` 的 24 个工具耗尽 + 6 个输出耗尽用例 | 断言 `status='exhausted'`、结论长度 ≥ 20 且含工单号、升级记录落库、失败工具体从未执行、无退款/工单副作用；成功路径的 `AssistantAnswer.conclusion` 本身 `min_length=1` |
| 工具声明与输出结构不许放宽；现有运行/重试用例要过 | `schemas.py`（`extra='forbid'`、枚举、正则、数值范围、`conclusion` 非空）与 `tools.py` 的 `Annotated[..., Field(...)]` | 坏参数覆盖错误类型/正则/枚举/范围/缺字段/空串，全部仍由严格 schema 拦截后重试；未改动 `pydantic_ai/` 任何核心代码。仓库现有 `tests/test_retry_feedback.py`（66 通过/6 跳过）、`tests/test_agent.py` 与 `tests/test_tools.py` 的 retry 选择（112 通过）、`tests/test_run_cancellation.py`+`tests/test_run_timeout.py`（152 通过）均保持通过 |
| 一轮问答额外开销 ≤ 20 ms（验收 35 ms，基线 55 ms 量级） | `assistant.py` 只构造一次 `Agent` 并跨 300 场景/300 次计时复用；schema 只在构造时生成；热路径无重复编译 | `benchmark.run_overhead_gate` 预热 30 次后计时 300 次，报告中位/p95/均值/最大，并对照“每轮重建 Agent”的朴素写法；门禁为中位 ≤ 20 ms 且 p95 ≤ 35 ms |

## 300 场景分布（确定性种子 `20261211`）

| 类别 | 数量 | 验证要点 |
| --- | ---: | --- |
| `happy_multi` | 100 | 两次模型请求之间的工具链，第二个脚本从首个工具返回 JSON 推导金额 |
| `happy_batch` | 30 | 一个响应里共发两个工具，`sequential=True` 屏障 + 台账交接 |
| `recover_bad_args` | 90 | 1–2 次格式错误后修正；只重跑失败步骤，计数与历史连续性 |
| `exhaust_tool_retries` | 24 | 工具参数持续非法，预算耗尽后的显式结论与升级 |
| `exhaust_output_retries` | 6 | 结构化输出校验持续失败，同样给出显式结论 |
| `cancel_during_model` | 12 | 模型请求阻塞时 `CancellationToken.cancel()` |
| `cancel_during_tool` | 12 | 退款工具卡在下游门禁时取消，绝不提交 |
| `cancel_timeout_watchdog` | 6 | 0.05 s 看门狗触发同一取消路径 |
| `long_memory_recall` | 20 | 长期记忆事实进入 `AgentInfo.instructions` 并被回答引用 |

## 代码结构

- `schemas.py`：严格的工具领域模型与 `AssistantAnswer` 输出结构。
- `tools.py`：五个客服工具及其严格参数约束；退款工具是链式屏障。
- `services.py`：确定性内存后端（客户/订单/退款/工单/升级）、调用计数、有序事件日志、
  取消门禁。
- `chain.py`：同轮工具结果台账。
- `memory.py`：事实台账、有界滚动摘要、按完整轮折叠历史。
- `deps.py`：`CustomerDeps` 与 `CustomerSession`。
- `assistant.py`：复用型 `CustomerServiceAssistant`、步骤内重试配置、耗尽结论映射、
  取消透传、历史边界维护。
- `scenarios.py`：脚本路由、300 场景生成器与逐条不变量断言。
- `benchmark.py`：契约套件 + 开销门禁 + 20 轮内存门禁 + 报告/CLI。

生产接入时把 `build_assistant('openai:gpt-...')`（或任意 `Model`）注入真实模型，
把 `CustomerServiceBackend` 换成真实订单/支付客户端即可；编排、重试边界、取消、
记忆与结论策略不需要改变。
