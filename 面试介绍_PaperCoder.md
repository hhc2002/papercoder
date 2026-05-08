# PaperCoder 面试介绍手册

> 基于真实代码，覆盖「开场介绍 → 技术深挖 → 反问」全流程

---

## 一、开场介绍（90秒版本）

> 面试官说「介绍一下你做过的项目」时，用这段，控制在1.5分钟内。

---

**示例话术：**

> 我做了一个叫 PaperCoder 的系统，解决的核心痛点是：读一篇 AI 论文，从理解算法到跑出代码框架通常需要几小时，而且很容易遗漏关键细节。
>
> 我用 **LangGraph 编排了一个五节点多 Agent 流水线**，给定一个 arXiv ID 或论文标题，系统会自动完成四件事：检索相关文献背景、解析 PDF 提取算法、生成可运行代码骨架、输出 Mermaid 流程图。
>
> 架构上的核心设计是 **Researcher 和 Coder 并行执行**，Reviewer 汇合后做 LLM-as-Judge 三维评分，分数不达标就携带反馈退回 Coder 重来——这是 Self-Refine 模式，最多迭代三轮防止死循环。
>
> 技术栈主要是 LangGraph + LangChain，LLM 支持 Gemini / Claude / GPT-4o 三供应商自动 fallback，检索端用了 arXiv、Semantic Scholar、Tavily 和本地 RAG（LlamaIndex + ChromaDB）。实际用 Attention is All You Need 和 LLaDA-V 验证过效果。

---

## 二、深挖问题 & 标准答案

### 【模块一：LangGraph 图设计】

---

**Q1：你为什么选 LangGraph，而不是直接写串行脚本或者用 AutoGen？**

> **答：**
> 串行脚本的问题是 Researcher 和 Coder 逻辑上完全独立——Researcher 去查文献，Coder 去解析 PDF——没有理由让它们串行等待。LangGraph 原生支持 fan-out/fan-in，两个 `add_edge("planner", "researcher")` 和 `add_edge("planner", "coder")` 就实现了并行，框架自动等待两路都完成再进 Reviewer，这块零手写并发代码。
>
> 选 LangGraph 而不是 AutoGen 是因为这个场景的控制流是**有向图，不是对话**。AutoGen 更适合 Agent 之间自由协商的场景，而我的流程是确定性的 DAG，每个节点职责明确，LangGraph 的 StateGraph 模型更匹配。另外 LangGraph 的 Checkpointer 机制可以做会话级断点续跑，这对长时间运行的论文处理任务很实用。

---

**Q2：LangGraph 的并行是怎么实现的？Researcher 和 Coder 同时写 State，会不会冲突？**

> **答：**
> LangGraph 并行的原理是：当多条 `add_edge` 从同一个节点出发时，编译后的图会在运行时把这些下游节点放入同一个执行批次（batch），底层用 asyncio 或线程池并发调用。
>
> 冲突问题靠 **State reducer** 解决。在 `state.py` 里，`PaperCoderState` 的每个字段都有隐式或显式的 reducer：
> - Researcher 写 `retrieved_docs`，Coder 写 `paper_content`、`code_draft`、`diagram` 等——这两组字段完全不重叠，天然无冲突。
> - 如果两个节点确实要写同一字段，可以用 `Annotated[List, operator.add]`（列表合并）或自定义 `_last_value` 函数（取后写的值）。
>
> 实际代码里定义了一个 `_last_value(a, b): return b if b is not None else a`，用于处理可能同时更新的字段，确保合并语义确定。

---

**Q3：条件边（Conditional Edge）是怎么写的？`should_refine` 函数怎么工作？**

> **答：**
> 在 `graph.py` 里用 `add_conditional_edges` 注册：
>
> ```python
> graph.add_conditional_edges(
>     "reviewer",
>     should_refine,
>     {"refine": "coder", "report": "reporter"}
> )
> ```
>
> `should_refine` 是一个普通 Python 函数，接收当前 State，返回字符串键名。逻辑是：
> - `score >= 6.0` → 返回 `"report"`，进 Reporter
> - `score < 6.0` 且 `iteration < 3` → 返回 `"refine"`，退回 Coder
> - 特殊情况：没有 PDF 且分数持续低于 4.0，重跑 Coder 也不会有改善，直接 `"report"` 跳过循环
>
> `iteration` 字段在每次 Reviewer 执行后 +1（`return {"iteration": iteration + 1}`），这是 Circuit Breaker 的计数器，防止 Self-Refine 无限循环。

---

**Q4：MemorySaver 是什么？和 FAISS 长期记忆有什么区别？**

> **答：**
> 这两层记忆解决不同粒度的问题：
>
> | | MemorySaver | FAISS 长期记忆 |
> |---|---|---|
> | 作用域 | 单次运行的会话内 | 跨会话、跨论文 |
> | 存储内容 | 每一步的 State 快照 | 已处理论文的摘要向量 |
> | 使用场景 | 断点续跑、调试 | Planner 查历史避免重复检索 |
> | 实现 | LangGraph 内置，内存中 | FAISS + sentence-transformers，落盘 |
>
> MemorySaver 通过 `thread_id` 隔离会话：同一个 `thread_id` 的多次 `invoke` 会接续上次的 State，可以在 Reviewer 这步暂停、人工干预后继续。FAISS 记忆是 Reporter 最后写入的，下次处理新论文时 Planner 会先向量检索 top-3 历史，作为上下文减少重复工作。

---

### 【模块二：各节点实现细节】

---

**Q5：Planner 节点用了 `with_structured_output`，这是什么？比直接让 LLM 输出 JSON 好在哪？**

> **答：**
> `with_structured_output` 是 LangChain 对 LLM 结构化输出的封装，底层根据模型能力自动选择最优策略：
> - 支持 function calling 的模型（GPT-4o、Claude、Gemini）→ 用 Tool/Function calling，JSON 在 tool result 字段里，不混在正文
> - 不支持的模型 → 降级到 JSON mode 或 prompt 约束
>
> 比直接让 LLM 输出 JSON 好的地方：
> 1. **自动 Pydantic 校验**：`PlannerOutput` 定义了 `research_tasks: List[SubTask]`，字段类型错误会抛异常，捕获后走 fallback，不会产生静默的数据错误
> 2. **Field 约束强制执行**：`priority: int = Field(ge=1, le=3)` 在模型输出时就限制了范围
> 3. **代码可读性**：调用方拿到的是 `plan.research_tasks`，不是 `json.loads(result)["research_tasks"]`
>
> 实际代码里 `structured_llm.invoke(messages)` 直接返回 `PlannerOutput` 实例，失败时 except 块给出一个默认的 4 任务列表兜底，确保流程不中断。

---

**Q6：Researcher 节点用了 Tool Calling Agent，`AgentExecutor` 和 `create_tool_calling_agent` 是怎么配合的？**

> **答：**
> 这是 LangChain 的 ReAct/Tool Calling 模式，三个组件各有分工：
>
> 1. **`create_tool_calling_agent(llm, tools, prompt)`**：把 LLM 和工具列表绑定，生成一个 Runnable。LLM 每次输出时，如果判断需要调用工具，会输出 `tool_calls` 字段（结构化的工具名+参数），agent 解析后执行工具，把结果放回 `agent_scratchpad`。
>
> 2. **`AgentExecutor`**：驱动 Think → Act → Observe 循环，`max_iterations=5` 是硬上限，防止工具调用失控。`verbose=True` 会打印每一步的推理过程，调试非常方便。
>
> 3. **`MessagesPlaceholder(variable_name="agent_scratchpad")`**：在 prompt template 里占位，每轮迭代把历史 tool 调用和结果注入这里，让 LLM 能看到之前做了什么。
>
> 四个工具（arXiv / Semantic Scholar / Tavily / 本地RAG）以 LangChain `@tool` 装饰器封装，Researcher 的 LLM 会自主决定调用顺序和次数，不用硬编码"先查arXiv再查S2"这种逻辑。

---

**Q7：Coder 的 Mermaid 流程图为什么要用结构化生成，而不是直接让 LLM 输出文本？**

> **答：**
> 直接让 LLM 生成 Mermaid 文本有两类高频错误：
> 1. **括号冲突**：Mermaid 语法里 `A(text)` 是圆角矩形，`A["text"]` 是方括号矩形，LLM 经常混用，比如 `A(Self-Attention(Q,K,V))` 里面嵌套了括号，直接报解析错误
> 2. **孤立节点**：LLM 有时会声明节点但忘记连线，或者引用了从未声明的节点 ID
>
> 结构化方案是：让 LLM 用 `with_structured_output(MermaidDiagram)` 只输出 JSON（nodes + edges 列表），然后 `_build_mermaid()` 函数**程序化拼接**语法字符串：
> - `label.replace('"', "'")` 避免引号冲突
> - diamond 节点用 `{"{label}"}` 语法，round 用 `(["{label}"])`
> - 每条边来自 edges 列表，不会产生孤立节点
>
> 还有降级链：结构化失败 → 让 LLM 输出原始文本 → 用正则 `_extract_mermaid_block()` 提取并修复括号 → 兜底用一个最简三节点图。层层保底确保流程图字段永远不为空。

---

**Q8：Reviewer 的评分权重是怎么设计的？为什么去掉了 GitHub 相关性维度？**

> **答：**
> 最终权重是 `综合分 = 算法准确性×0.40 + 代码质量×0.35 + 流程图×0.25`，pass 线是 6.0 分。
>
> 权重这样设是因为：论文精读最核心的价值是理解算法，所以准确性权重最高；代码骨架是用户实际会用的产出，其次；流程图是辅助理解，最低。
>
> **去掉 GitHub 维度**是一个踩坑后的修复。早期版本里有"GitHub 相关实现的匹配度"这个维度，但 GitHub 检索结果不稳定——有些论文根本没有公开实现，有些结果是不相关的同名项目。导致分数受运气影响，经常触发不必要的重跑迭代，浪费 LLM 调用成本。修复方案是：GitHub 检索结果只用于 Reporter 的报告展示（告诉用户"有哪些开源参考"），完全不参与 Reviewer 评分。这是**关注点分离**的典型例子。

---

### 【模块三：工程设计与权衡】

---

**Q9：LLM Factory 的 `lru_cache(maxsize=1)` 是什么意思？为什么这样设计？**

> **答：**
> `@lru_cache(maxsize=1)` 让 `get_llm()` 变成**单例工厂**——第一次调用时初始化 LLM 实例，之后所有调用直接返回缓存的同一个对象，不会重复创建。
>
> 这样设计有两个原因：
> 1. **避免重复初始化开销**：LangChain 的 ChatModel 初始化时会验证 API Key、建立连接等，每次节点执行都重新 `get_llm()` 如果没有缓存会很浪费
> 2. **Fallback 逻辑只跑一次**：`get_llm()` 内部会按 `[Gemini, Claude, OpenAI]` 顺序尝试，找到第一个可用的就返回，这个探测过程只应该在启动时做一次
>
> 注意 `maxsize=1` 不是 LRU 的"最多缓存1个键"，而是函数无参数时等价于只有一个缓存槽，即全局单例。

---

**Q10：Researcher 的输出为什么要做二次压缩？1200字的限制是怎么来的？**

> **答：**
> Researcher 是 Tool Calling Agent，最多跑 5 轮工具调用，每个工具（arXiv、S2、Tavily、RAG）的返回结果可能各有几千字，拼在一起很容易超过几千字。
>
> 问题是这个输出要作为 Coder 节点的 `research_context` 输入，Coder 还要处理 PDF 全文，两者加起来可能让下游节点的 prompt 超过 LLM 的上下文窗口，或者让输出质量下降（长上下文里"迷失"的问题）。
>
> 1200 字是经验值，大约对应 1000 个 token，给 Coder 的 prompt 预留足够空间的同时保留足够的检索信息密度。超过时会发第二次 LLM 调用做压缩，按固定格式（核心论文/相关工作/技术背景/关键资源）重新组织，这个格式本身也是信息压缩的有效手段。

---

**Q11：如果让你改进这个系统，你会优先做什么？**

> **答：**（展示对系统瓶颈的真实理解，而不是背方案文档）
>
> **最高优先级：解决 Self-Refine 时重复解析 PDF 的问题。** 当前实现里，每次 Reviewer 打回 Coder 重跑，Coder 都会重新调用 `parse_paper()` 解析 PDF，这个操作很慢（PyMuPDF + 视觉 LLM）。其实 `paper_content`、`algo_description`、`pseudocode` 在第一轮 Coder 执行后就应该缓存在 State 里，重跑时只需要用 feedback 改进代码和流程图，不需要重新解析。只需要在 `coder_node` 里加一个判断：`if not algo_description: parse_paper()`。
>
> **其次：LangSmith 可观测性。** 现在只有 `print` 打日志，生产环境下根本不知道哪次 LLM 调用慢、哪个工具失败率高。接入 LangSmith 后每次 `invoke` 都有 trace，可以直接在 UI 里看 token 消耗、每步耗时、失败原因。
>
> **第三：异步化。** 目前 Researcher 的四个工具调用是 Agent 串行决策的，可以改成 `asyncio.gather` 四路并发，理论上可以把 Researcher 耗时降低 50% 以上。

---

### 【模块四：可能的追加问题】

---

**Q12：RAG 是怎么实现的？LlamaIndex 和 ChromaDB 各起什么作用？**

> **答：**
> LlamaIndex 负责**文档处理层**：读取 `rag/` 和 `papers/` 两个目录里的 PDF，用 `SimpleDirectoryReader` 解析，按固定 chunk size 分块，调用 embedding 模型（sentence-transformers）把每块转成向量。
>
> ChromaDB 负责**向量存储和检索层**：存储 LlamaIndex 处理好的向量块，支持语义相似度查询。查询时传入用户的 query，返回 top-k 最相关的文本块。
>
> 本地 RAG 的用途是检索用户自己放的参考论文（`rag/` 目录）和之前 arXiv 下载缓存（`papers/` 目录），给 Researcher 提供"已有的本地知识"，补充在线检索可能覆盖不到的内容。

---

**Q13：你的系统如何保证 LLM 输出的代码不会被 markdown 代码块包裹？**

> **答：**
> 这是一个实际踩过的坑。早期版本里 LLM 生成的代码前面会有 ` ```python `，后面有 ` ``` `，直接写到 `.py` 文件里就是无效的 Python 文件。
>
> 修复方式是在 Prompt 里明确写：**"只输出纯 Python 代码，不要有任何 markdown 代码块标记（不要 ```python 或 ```），不要有任何解释性前言或总结文字。"** 这是在 `CODE_GEN_SYSTEM` 里用加粗强调的 negative instruction。
>
> 如果模型仍然不服从（Gemini 有时会忽略这个约束），Reporter 里还有一层后处理，用正则把 ` ```python...``` ` 包裹剥掉，确保写入文件的是纯代码。

---

**Q14：多供应商 fallback 的顺序是 Gemini → Claude → OpenAI，为什么这个顺序？**

> **答：**
> Gemini 2.0 Flash 有相对大的免费额度，对于论文处理这种 token 消耗较大的场景，优先用免费的可以降低开发测试成本，所以放第一。Claude Sonnet 效果很好但计费，放第二。OpenAI GPT-4o 也计费，放第三。
>
> 顺序可以通过环境变量 `MODEL_PROVIDER` 覆盖：设成 `anthropic` 就变成 Claude → Gemini → OpenAI 的顺序。生产环境可能会把最稳定的模型放第一，而不是最便宜的。

---

## 三、反问面试官（建议用1-2个）

- **"你们现在的 Agent 系统是怎么做可观测性的？LangSmith 还是自研 tracing？"**
  （展示你知道这是工程化的关键问题）

- **"评估 Agent 输出质量，你们有什么系统性的 benchmark 方案？除了人工 review 之外？"**
  （展示你知道 LLM-as-Judge 是当前行业痛点）

---

## 四、一句话总结（备用）

> 这个项目的核心价值是：把「论文 → 可运行代码 + 可视化流程图」的过程自动化，通过 LangGraph 的并行图 + Self-Refine 循环实现，技术上最值得深聊的是**状态机设计**、**结构化输出的稳定性工程**，以及**多 Agent 并行时的 State 一致性**。
