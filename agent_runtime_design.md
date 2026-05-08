# From Fixed Workflow to Strong Agent Runtime

## 1. Core Point

PaperCoder 当前的问题不是 LangGraph 不能用，而是它把流程钉死成了：

```text
Planner -> Researcher/Coder -> Reviewer -> Reporter
```

这适合论文综述、代码骨架、流程图这类固定产物，但不适合做真正可靠的代码准确性审查。原因是代码准确性不是一次 Reviewer 打分能判断的，它需要执行、测试、对照、定位错误、修改、再验证。

因此更合理的底层范式是：

```text
Goal -> Plan -> Act -> Observe -> Verify -> Replan -> Finalize
```

LangGraph 可以继续做外层阶段编排，但每个核心阶段内部应该是动态 agent loop，而不是一次 LLM 调用。

---

## 2. Why Fixed Graph Is Not Enough

固定 LangGraph 的优势：

- 控制流清晰
- 节点职责明确
- 容易调试
- 适合稳定流程
- 适合产品化 pipeline

但它的问题也明显：

- 节点和边需要提前定义
- 审查逻辑容易变成一个 LLM-as-Judge prompt
- 工具调用路径不够动态
- 失败恢复能力弱
- 难以根据测试错误临时改变策略
- 不适合 repo 级代码修改和验证

代码准确性评估不是一个静态评分问题，而是一个动态闭环问题。

例如生成论文代码后，真正的验证过程应该是：

```text
1. 检查 Python 语法
2. 检查依赖是否完整
3. import 生成代码
4. 构造 toy input
5. 跑 forward
6. 检查 tensor shape
7. 检查 loss 是否可计算
8. 和论文公式对照
9. 和开源实现对照
10. 发现错误后修改代码
11. 再跑测试
```

这不是 `Coder -> Reviewer -> Coder` 能自然覆盖的。

---

## 3. Strong Agent Loop

推荐核心循环：

```text
Goal
  -> Plan
  -> Act
  -> Observe
  -> Verify
  -> Replan
  -> Finalize
```

### 3.1 Goal

Goal 是用户目标的结构化表达。

输入不应该只是自然语言，而要被解析成：

```yaml
goal:
  objective: "复现论文中的核心模型，并生成可运行代码"
  task_type: "paper_to_code"
  constraints:
    - "保留论文核心算法"
    - "生成 Python 代码"
    - "至少通过 smoke test"
  expected_artifacts:
    - "review.md"
    - "implementation.py"
    - "verification_report.md"
  success_criteria:
    - "代码语法正确"
    - "模型可实例化"
    - "toy input forward 通过"
    - "关键算法模块与论文描述一致"
```

Goal 阶段的输出是后面所有评测的基准。

如果 Goal 没有结构化，后面的 Verify 就会变成随意判断。

---

### 3.2 Plan

Plan 不是一次性写死的完整路线，而是当前最优计划。

示例：

```yaml
plan:
  steps:
    - id: S1
      name: "解析论文"
      expected_output: "paper_facts"
    - id: S2
      name: "提取算法模块"
      expected_output: "algorithm_spec"
    - id: S3
      name: "生成初版代码"
      expected_output: "implementation.py"
    - id: S4
      name: "运行验证"
      expected_output: "test_result"
    - id: S5
      name: "修复失败项"
      expected_output: "patched_code"
```

Plan 必须包含：

- 当前要做什么
- 为什么做
- 需要哪些工具
- 预期产物是什么
- 如何判断这一步完成

---

### 3.3 Act

Act 是执行动作，不限于 LLM 生成文本。

动作可以是：

```text
read_file
write_file
apply_patch
run_command
search_web
search_arxiv
parse_pdf
query_vector_memory
run_unit_test
inspect_trace
compare_implementation
```

每个 action 应该有统一 schema：

```yaml
action:
  type: "run_command"
  input:
    command: "python -m pytest tests/test_model.py"
  risk_level: "execution"
  timeout_sec: 60
  expected_observation:
    - "exit_code"
    - "stdout"
    - "stderr"
```

这一步的重点是工具协议，而不是 prompt。

强 agent 的核心差异在于：它能选择工具、执行工具、读结果，再决定下一步。

---

### 3.4 Observe

Observe 是把工具输出转成 agent 可用的状态。

原始输出：

```text
RuntimeError: mat1 and mat2 shapes cannot be multiplied (2x128 and 64x64)
```

结构化 observation：

```yaml
observation:
  status: "failed"
  source: "smoke_test"
  error_type: "shape_mismatch"
  location: "MultiHeadAttention.forward"
  evidence:
    - "input tensor shape: [2, 128]"
    - "linear weight shape: [64, 64]"
  likely_causes:
    - "d_model inconsistent"
    - "missing projection before attention"
```

没有 Observe 层，agent 就只能把 stdout/stderr 整段塞回 prompt，稳定性会很差。

---

### 3.5 Verify

Verify 是整个体系最关键的地方。

它不应该只靠 LLM Judge，而应该分层：

```text
Verify =
  deterministic checks
  + execution checks
  + semantic checks
  + judge checks
```

#### Deterministic Checks

```text
- 代码是否能 ast.parse
- 文件是否存在
- 必需章节是否存在
- Mermaid 是否合法
- import 是否可解析
```

#### Execution Checks

```text
- import generated module
- instantiate model
- run toy forward
- compute toy loss
- run unit tests
- run minimal benchmark
```

#### Semantic Checks

```text
- 代码模块是否覆盖论文关键组件
- 变量命名是否对应公式
- forward 流程是否对应算法描述
- 是否缺少核心 loss / attention / update rule
- 是否和参考实现结构大体一致
```

#### Judge Checks

LLM Judge 只负责难以程序化的部分：

```text
- 算法理解是否忠实
- 代码结构是否合理
- 报告是否有洞察
- 是否存在明显幻觉
```

推荐评分：

```text
VerifyScore =
  30% deterministic
+ 30% execution
+ 25% semantic
+ 15% llm_judge
```

这样 LLM Judge 不再是唯一评判者。

---

### 3.6 Replan

Replan 根据 Verify 结果决定下一步。

不是简单地“低于 6 分就重跑 Coder”，而是精准路由：

```yaml
if syntax_error:
  next_action: "patch_code"
elif import_error:
  next_action: "fix_dependency_or_module_name"
elif shape_mismatch:
  next_action: "inspect_model_dimensions"
elif semantic_missing_core_module:
  next_action: "regenerate_specific_module"
elif report_low_quality:
  next_action: "rewrite_report_section"
else:
  next_action: "finalize"
```

Replan 的价值是让 agent 从“重生成”变成“定位问题并修复”。

---

### 3.7 Finalize

Finalize 不是简单输出结果，而是收束所有 artifact 和证据。

最终产物应该包括：

```text
- generated code
- review/report
- verification report
- failed and passed checks
- unresolved risks
- tool trace summary
- cost and latency summary
```

示例：

```yaml
final:
  status: "passed_with_risks"
  artifacts:
    code: "output/implementation.py"
    report: "output/review.md"
    verification: "output/verification_report.md"
  scores:
    deterministic: 100
    execution: 80
    semantic: 72
    llm_judge: 78
    overall: 82
  unresolved_risks:
    - "未复现完整训练实验"
    - "未验证论文主表指标"
```

---

## 4. Runtime Architecture

建议抽象成以下模块：

```text
AgentRuntime
├── GoalParser
├── Planner
├── ToolRegistry
├── Executor
├── Observer
├── Verifier
├── Replanner
├── ArtifactStore
├── MemoryStore
└── TraceStore
```

### ToolRegistry

统一管理工具：

```yaml
tool:
  name: "run_tests"
  description: "Run project tests"
  input_schema: "RunTestsInput"
  output_schema: "RunTestsOutput"
  risk_level: "execution"
  timeout_sec: 120
```

### Verifier

统一管理评测：

```yaml
verifier:
  name: "code_smoke_test"
  type: "execution"
  weight: 0.3
  required: true
```

### ArtifactStore

保存每一步产物：

```text
artifacts/
  run_001/
    goal.yaml
    plan.yaml
    actions.jsonl
    observations.jsonl
    verification.json
    final.md
```

---

## 5. How LangGraph Should Be Used

LangGraph 不应该被完全丢掉，它适合做宏观生命周期：

```text
ingest_goal
  -> agent_loop
  -> final_report
```

或者：

```text
ResearchStage
  -> ImplementationStage
  -> VerificationStage
  -> FinalizationStage
```

但每个 stage 内部应该允许动态 loop。

推荐结构：

```text
LangGraph = outer workflow
AgentRuntime = inner intelligence loop
Verifier = quality gate
ToolRegistry = capability layer
```

这样既保留了 LangGraph 的可控性，又不会被固定节点限制。

---

## 6. Minimal Migration Path for PaperCoder

### Phase 1: Standardize Evaluation

新增：

```text
papercoder/eval/cases.yaml
papercoder/eval/run_benchmark.py
papercoder/eval/results/
```

先把评测变成可重复运行。

### Phase 2: Add Verification Report

Reporter 不只输出综述和代码，还要输出：

```text
verification_report.md
```

内容包括：

```text
- syntax check
- mermaid check
- smoke test
- keyword coverage
- LLM judge
- unresolved risks
```

### Phase 3: Replace Simple Reviewer with Verifier

当前：

```text
Coder -> Reviewer -> Coder
```

改成：

```text
Coder -> Verifier -> Replanner -> Coder/Patcher
```

### Phase 4: Add ToolRegistry

把工具从节点内部硬编码改为注册式：

```text
arxiv_search
semantic_scholar_search
web_search
parse_pdf
github_search
run_python
check_syntax
smoke_test
```

### Phase 5: Add Dynamic Agent Loop

最终变成：

```text
GoalParser
  -> RuntimeLoop
      -> Plan
      -> Act
      -> Observe
      -> Verify
      -> Replan
  -> Finalize
```

---

## 7. Practical Conclusion

如果目标是论文总结和代码骨架，固定 LangGraph pipeline 够用。

如果目标是类似 Claude Code / Hermes 的强 agent，需要把重点从“节点编排”转向“动态执行和验证”：

```text
Fixed workflow solves process control.
Strong agent runtime solves uncertainty.
```

PaperCoder 的下一步不是继续加 Reviewer prompt，而是：

```text
1. 标准化 Goal
2. 工具协议化
3. Verify 多层化
4. Replan 精准化
5. Artifact 和 Trace 持久化
```

这才有机会从论文处理 pipeline 变成真正能写、跑、查、改、验的强 agent。
