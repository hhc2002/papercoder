"""
确定性自动评估指标
- check_code_syntax     : AST 语法检测
- run_code_smoke_test   : 子进程实跑代码验证可运行性
- validate_mermaid      : 流程图结构校验
- keyword_coverage      : 关键词覆盖率
- evaluate_consistency  : 多次 LLM-as-Judge 均值/方差
"""
import ast
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

from .judge import evaluate_output, JudgeScore


# ── 1. 代码语法检测 ───────────────────────────────────────────────────────────

def check_code_syntax(code: str) -> dict:
    """
    用 AST 检查 Python 代码是否语法正确，不需要实际执行。
    返回 {"syntax_ok": bool, "error": str | None}
    """
    try:
        ast.parse(code)
        return {"syntax_ok": True, "error": None}
    except SyntaxError as e:
        return {"syntax_ok": False, "error": f"第 {e.lineno} 行: {e.msg}"}
    except Exception as e:
        return {"syntax_ok": False, "error": str(e)}


# ── 1b. 代码冒烟运行（真跑一次）──────────────────────────────────────────────

_SMOKE_HARNESS_SYSTEM = """你是一位 Python 工程师。给定一段算法实现代码，在末尾追加一个最小的
`if __name__ == "__main__":` 测试块：

- 实例化主模型类（使用论文里的最小合理超参数，比如 d_model=64, n_heads=4, n_layers=2）
- 用 torch.randn / torch.randint 构造一个 batch=2 的 dummy 输入
- 跑一次前向 forward
- print 输出张量的 shape 或关键值

只输出要追加的测试代码本体（包括 import 和 if __name__ 块），不要重复上面的算法代码，
不要任何 markdown 代码块标记（不要 ```python 或 ```）。如果代码里有 TODO/NotImplementedError，
请在 dummy 输入处给出可行的替代。"""


def run_code_smoke_test(code: str, query: str = "", timeout: int = 30) -> dict:
    """
    真跑一次生成的代码骨架，验证端到端可运行。
    流程：
      1. 先过 AST 语法检查
      2. 若代码里没有 `if __name__`，调用 LLM 追加一个最小测试主块
      3. 写入临时 .py 文件
      4. subprocess 子进程执行，超时保护
      5. 捕获 exit_code / stdout / stderr
    """
    syntax = check_code_syntax(code)
    if not syntax["syntax_ok"]:
        return {
            "runnable": False, "exit_code": -1,
            "stdout": "", "stderr": "",
            "duration": 0.0, "has_main": False,
            "error": f"语法错误: {syntax['error']}",
        }

    has_main = "if __name__" in code
    runnable_code = code

    if not has_main:
        try:
            from langchain_core.messages import SystemMessage, HumanMessage
            from ..llm_factory import get_llm
            llm = get_llm()
            resp = llm.invoke([
                SystemMessage(content=_SMOKE_HARNESS_SYSTEM),
                HumanMessage(content=f"论文主题：{query}\n\n算法代码（节选）：\n{code[:6000]}"),
            ])
            test_block = resp.content.strip()
            if test_block.startswith("```"):
                test_block = re.sub(r'^```(?:python)?\s*|\s*```$', '', test_block, flags=re.DOTALL)
            runnable_code = code + "\n\n\n# === smoke test harness ===\n" + test_block
        except Exception as e:
            return {
                "runnable": False, "exit_code": -1,
                "stdout": "", "stderr": "", "duration": 0.0,
                "has_main": False,
                "error": f"测试块生成失败: {e}",
            }

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False, encoding="utf-8"
        ) as f:
            f.write(runnable_code)
            tmp_path = f.name

        start = time.time()
        try:
            proc = subprocess.run(
                [sys.executable, tmp_path],
                capture_output=True, text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return {
                "runnable": False, "exit_code": -1,
                "stdout": "", "stderr": "",
                "duration": float(timeout), "has_main": has_main,
                "error": f"执行超时（> {timeout}s）",
            }
        duration = time.time() - start

        return {
            "runnable": proc.returncode == 0,
            "exit_code": proc.returncode,
            "stdout": proc.stdout[-2000:],
            "stderr": proc.stderr[-2000:],
            "duration": round(duration, 2),
            "has_main": has_main,
            "error": None if proc.returncode == 0 else "非零退出码",
        }
    finally:
        if tmp_path:
            try:
                Path(tmp_path).unlink()
            except Exception:
                pass


# ── 2. Mermaid 结构校验 ───────────────────────────────────────────────────────

def validate_mermaid(diagram: str) -> dict:
    """
    检查 Mermaid 流程图的基本结构合法性。
    返回：
      has_header   — 是否有 graph/flowchart 声明
      node_count   — 声明的节点数
      edge_count   — 连边数
      orphan_nodes — 声明了但没有连边的节点列表
      valid        — has_header 且 orphan_nodes 为空
    """
    lines = diagram.strip().splitlines()
    has_header = bool(lines) and re.match(
        r'\s*(graph|flowchart)\s+\w+', lines[0], re.IGNORECASE
    ) is not None

    # 提取所有声明的节点 ID（形如 A[...] A(...) A{...} A((...))）
    declared = set(re.findall(r'\b([A-Za-z_]\w*)\s*[\[({]', diagram))

    # 提取所有出现在连边里的节点 ID（形如 A --> B 或 A -- text --> B）
    edge_nodes: set[str] = set()
    for m in re.finditer(r'([A-Za-z_]\w*)\s*(?:--|-->|==|~~)', diagram):
        edge_nodes.add(m.group(1))
    for m in re.finditer(r'(?:-->|==|~~>)\s*([A-Za-z_]\w*)', diagram):
        edge_nodes.add(m.group(1))

    edge_count = len(re.findall(r'-->', diagram))
    orphans = sorted(declared - edge_nodes) if declared else []

    return {
        "has_header": has_header,
        "node_count": len(declared),
        "edge_count": edge_count,
        "orphan_nodes": orphans,
        "valid": has_header and len(orphans) == 0,
    }


# ── 3. 关键词覆盖率 ──────────────────────────────────────────────────────────

def keyword_coverage(algo_description: str, abstract: str) -> dict:
    """
    从摘要提取关键技术词（大写缩写 + 驼峰/下划线专有名词），
    统计在 algo_description 里的覆盖比例。
    不需要 ground truth，摘要本身即参考。
    返回 {"coverage": float, "total": int, "matched": int, "missing": list}
    """
    # 提取大写缩写（如 BERT, MHA, FFN）
    abbrevs = set(re.findall(r'\b[A-Z]{2,}\b', abstract))
    # 提取驼峰或含连字符的专有名词（如 Self-Attention, LayerNorm）
    camel = set(re.findall(r'\b[A-Z][a-z]+(?:[A-Z][a-z]+)+\b', abstract))
    # 提取带连字符的技术词（如 multi-head, layer-norm）
    hyphen = set(re.findall(r'\b\w+(?:-\w+)+\b', abstract))

    keywords = abbrevs | camel | hyphen
    if not keywords:
        return {"coverage": 1.0, "total": 0, "matched": 0, "missing": []}

    algo_lower = algo_description.lower()
    matched = {kw for kw in keywords if kw.lower() in algo_lower}
    missing = sorted(keywords - matched)

    coverage = len(matched) / len(keywords)
    return {
        "coverage": round(coverage, 3),
        "total": len(keywords),
        "matched": len(matched),
        "missing": missing,
    }


# ── 4. 多次评分一致性 ────────────────────────────────────────────────────────

def evaluate_consistency(
    query: str,
    algo_description: str,
    code_draft: str,
    diagram: str,
    text_review: str,
    n: int = 3,
) -> dict:
    """
    对同一输出跑 n 次 LLM-as-Judge，报告均值和标准差。
    std > 1.5 通常说明输出本身模糊或 Judge 不稳定。
    返回 {"mean": float, "std": float, "scores": list[float], "stable": bool}
    """
    scores: list[float] = []
    for i in range(n):
        try:
            result: JudgeScore = evaluate_output(
                query, algo_description, code_draft, diagram, text_review
            )
            scores.append(result.overall)
            print(f"[Consistency] 第 {i+1}/{n} 次评分: {result.overall:.1f}")
        except Exception as e:
            print(f"[Consistency] 第 {i+1}/{n} 次失败: {e}")

    if not scores:
        return {"mean": 0.0, "std": 0.0, "scores": [], "stable": False}

    mean = round(statistics.mean(scores), 2)
    std = round(statistics.stdev(scores) if len(scores) > 1 else 0.0, 2)
    return {
        "mean": mean,
        "std": std,
        "scores": scores,
        "stable": std <= 1.5,
    }


# ── 汇总入口 ─────────────────────────────────────────────────────────────────

def run_all_metrics(
    query: str,
    code: str,
    diagram: str,
    algo_description: str,
    abstract: str = "",
    execute: bool = False,
    execute_timeout: int = 30,
) -> dict:
    """
    一次性运行所有确定性指标，返回汇总结果。
    execute=True 会额外真跑一次代码（方案 B 冒烟测试），开销大，按需打开。
    （不含 evaluate_consistency，避免额外 LLM 调用开销）
    """
    syntax = check_code_syntax(code)
    mermaid = validate_mermaid(diagram)
    coverage = keyword_coverage(algo_description, abstract) if abstract else None
    smoke = run_code_smoke_test(code, query, timeout=execute_timeout) if execute else None

    print(
        f"\n[Metrics] 代码语法: {'✓' if syntax['syntax_ok'] else '✗'}"
        + (f" ({syntax['error']})" if syntax["error"] else "")
    )
    print(
        f"[Metrics] Mermaid: {'✓' if mermaid['valid'] else '✗'} "
        f"| 节点 {mermaid['node_count']} 边 {mermaid['edge_count']}"
        + (f" | 孤立节点: {mermaid['orphan_nodes']}" if mermaid["orphan_nodes"] else "")
    )
    if coverage:
        print(
            f"[Metrics] 关键词覆盖率: {coverage['coverage']*100:.0f}%"
            f" ({coverage['matched']}/{coverage['total']})"
        )
    if smoke is not None:
        status = "✓" if smoke["runnable"] else "✗"
        print(
            f"[Metrics] 代码实跑: {status} | 退出码 {smoke['exit_code']} "
            f"| 耗时 {smoke['duration']}s"
            + (f" | {smoke['error']}" if smoke["error"] else "")
        )
        if not smoke["runnable"] and smoke["stderr"]:
            tail = smoke["stderr"].strip().splitlines()[-3:]
            print("[Metrics]   stderr 末尾:")
            for line in tail:
                print(f"[Metrics]     {line}")

    return {
        "code_syntax": syntax,
        "mermaid": mermaid,
        "keyword_coverage": coverage,
        "smoke_test": smoke,
    }
