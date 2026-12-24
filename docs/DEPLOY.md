# 部署网页 demo

网页聊天（`app/chat.py`）和海龟汤（`app/soup.py`）都是 Gradio 应用，本机运行见 README。这里说明放到公网时要注意什么。

网页聊天里也能玩猜人物和海龟汤（`rag/skills.py`）。游戏状态只放在服务端内存里，服务重启后正在玩的游戏会丢；
对话历史存在用户浏览器的 localStorage 里，不在服务端。

## 要准备的东西

| 项目 | 大小 / 要求 | 说明 |
|---|---|---|
| bge-m3 模型 | 约 2.3GB 磁盘，加载后占几 GB 内存 | 第一次加载时从 Hugging Face 下载；查询时每次编码一句话，CPU 也够用 |
| 向量缓存 | 原文、白话两套各约 17MB（4365 块 × 1024 维 float32） | 预先建好（`rag.dense`、`rag.dense --trans`）随应用一起放，不要在启动时现编（约 12 分钟：原文约 5 分钟 + 白话约 7 分钟） |
| 原文和切块 | 几十 MB | `ingest.use_wikisource`、`ingest.trans_chunks` 生成 |
| OpenRouter key | 环境变量 `LLM_API_KEY`（或 `OPENROUTER_API_KEY`） | 只放在服务端（如平台的 Secrets），浏览器拿不到 |

## 控制花费

公开部署后任何人都能提问，花费随提问次数增长；多轮对话（每轮都带上前文）和失败重试会更贵。网页聊天自带这几道限制：

- `--daily-budget <美元>`：按接口返回的实际花费累计（OpenRouter，问答和游戏都算），当天用满后拒绝新消息，第二天清零（进程重启也会清零：Space 休眠后再唤醒就是一次重启，所以还要在服务商后台设总额度）。
  每题答完才记账，几个问题同时在答时总花费可能略超上限，所以它不是硬上限。
- 每个问题最长 500 字（`app/chat.py` 的 `MAX_QUESTION_CHARS`）；对话轮数不设上限。
- 用户点停止，或在回答过程中发了新消息，后台不再开始新的一次模型调用；正在进行的那次请求（包括它内部的限流重试）可能还会做完。
- 同时最多 8 个问题在回答（Gradio 的 `concurrency_limit`），其余排队；同一模型同时在途的请求数另有上限（`rag/calls.PER_MODEL`）。
- 游戏的每一问也要调用模型（猜人物单次请求 60 秒超时，一问最多 90 秒）。游戏的消息不经过上面的问题长度检查，
  花费计入 `--daily-budget`，预算用满后游戏也停。

局域网访问：`uv run python -m app.chat ... --lan` 监听 0.0.0.0，启动时打印局域网地址，同一网络里的手机、电脑都能打开。
不设密码，只在可信的网络里用；macOS 第一次可能弹出防火墙提示，要允许 Python 接受连接。

建议在 OpenRouter 给演示页专用 key 设置总额度。

话题限制（只回答三国历史问题）只靠 system prompt，代码不强制，别的请求仍会消耗模型调用。公网部署时可以考虑加检索分数阈值或分类器把关。

## 日志

公网设置 `RAG_GAME_LOG=0`，关闭应用的 JSONL 日志。SQLite 轨迹默认关闭，只有在本地调试时才建议开启 `RAG_TRAJECTORY=1`。不要上传日志和数据库。

## Hugging Face Spaces

Spaces 和 Gradio 配合最直接，但要注意：

- 硬件：实际用的是 ZeroGPU（`zero-a10g`），免费账号就能跑。按 Hugging Face 文档，邮箱已验证、注册满 30 天的免费个人账号
  可以免费托管最多 2 个 ZeroGPU 的 Gradio Space；Gradio Space 跑在 CPU Basic（2 vCPU / 16GB 内存，放得下模型）上则要付费计划（PRO）。
  没人访问一段时间后 Space 会休眠，再有人打开时自动重启。
- ZeroGPU 要求程序里有 `@spaces.GPU` 函数，真的 GPU 也只在这种函数里才有。Space 的入口 `app.py` 在启动时把 bge-m3 放到 cuda，
  给问题编码改成在 `@spaces.GPU` 函数里做，其余照常在 CPU 上跑；在别的硬件上 `@spaces.GPU` 不起作用，同一份入口在 CPU Basic 上也能跑。
  GPU 时间按访客算（文档写未登录每天 2 分钟、免费账号 5 分钟），每问一次只用零点几秒。
- 账号的预付余额（prepaid credits）用完时，平台会把 Space 暂停（页面返回 503，显示 "The space is paused"），不会自己恢复。
  只用免费配额时不用充值，`hf spaces restart <用户名>/<Space 名>` 重启即可；`hf spaces info` 的 `runtime.stage` 能看到当前状态。
- Space 的磁盘不持久：向量缓存随代码一起上传（网页只用白话一套，约 17MB）；bge-m3（约 2.3GB）在每次启动（包括休眠后的重启）时
  从 Hugging Face 下载（`rag/dense.load_model` 本地没有时会下载）。实测第一次部署从开始构建到能回答约 4 分钟，其中启动（含下载模型）约 2 分钟。
- 把 OpenRouter 的 LLM_API_KEY 放在 Space Secrets，设置 LLM_MODEL=deepseek/deepseek-v4.1-flash-1214。
- Gradio 的 Space 没有启动命令，入口是卡片里 `app_file` 指向的文件：在里面设好参数再调 `app.chat.main()`，例如
  `sys.argv = ["app.chat", "--lan", "--fold-documents", "--port", "7860", "--daily-budget", os.environ.get("DAILY_BUDGET", "1")]`。`--lan` 让它监听 0.0.0.0
  （Space 从外面转发到 7860 端口）；每日上限按进程算，Space 重启（包括休眠后）会重新计。
- Space 是公开的，任何人都能用，花费上限一定要设。

## 不部署也能展示

README 里的运行示例和截图就能说明功能；需要录屏时，用本机跑网页聊天录一段"提问 → 检索过程 → 回答 → 出处和引文核对"。

Space 仅携带译文、文书目录、固定版本清单、补丁和向量缓存。启动时从维基文库下载原文，生成切块并校验缓存。
