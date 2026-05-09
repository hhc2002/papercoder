"""
PaperCoder — 主入口
使用方式：
  python main.py "Attention Is All You Need"
  python main.py "arxiv:1706.03762"
  python main.py "LoRA: Low-Rank Adaptation" --pdf ./papers/lora.pdf
  python main.py "BERT" --no-judge
"""
import os
import sys
import json
import argparse
import uuid
from pathlib import Path
from dotenv import load_dotenv

# 加载 .env
env_path = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=env_path)

# LangSmith 可观测性（如配置了就自动启用）
if os.getenv("LANGCHAIN_API_KEY"):
    os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
    os.environ.setdefault("LANGCHAIN_PROJECT", "papercoder")
    print("[LangSmith] 追踪已启用")


def run(query: str, pdf_path: str = "", run_judge: bool = True,
        run_test: bool = False, test_timeout: int = 30):
    """
    运行 PaperCoder 完整流程

    Args:
        query: 论文标题 / arXiv ID / 研究问题
        pdf_path: 本地 PDF 路径（可选）
        run_judge: 是否运行 LLM-as-Judge 评估
        run_test: 是否真跑一次生成的代码（冒烟测试）
        test_timeout: 冒烟测试子进程超时秒数
    """
    from .graph import get_graph

    print(f"\n{'='*60}")
    print(f"🔬 PaperCoder 启动")
    print(f"📄 查询: {query}")
    if pdf_path:
        print(f"📁 PDF: {pdf_path}")
    print(f"{'='*60}\n")

    graph = get_graph()

    # 初始状态
    initial_state = {
        "query": query,
        "pdf_path": pdf_path or "",
        "subtasks": [],
        "memory_context": "",
        "retrieved_docs": [],
        "paper_content": "",
        "algo_description": "",
        "pseudocode": "",
        "code_draft": "",
        "code_verification": {},
        "diagram": "",
        "github_refs": [],
        "draft_report": "",
        "feedback": "",
        "score": 0.0,
        "iteration": 0,
        "final_output": {},
    }

    # 每次运行使用唯一 thread_id（支持 MemorySaver 断点续跑）
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    try:
        # 执行图
        final_state = graph.invoke(initial_state, config=config)
    except Exception as e:
        print(f"\n❌ 执行失败: {e}")
        import traceback
        traceback.print_exc()
        return None

    final_output = final_state.get("final_output", {})

    if not final_output:
        print("⚠️  未获得最终输出，请检查日志")
        return final_state

    # ── 打印三件套输出 ─────────────────────────────────────────────
    _print_final_output(final_output, final_state)

    # ── LLM-as-Judge 评估 ─────────────────────────────────────────
    if run_judge:
        print("\n[Judge] 正在进行质量评估...")
        try:
            from .eval.judge import evaluate_output, print_score
            score = evaluate_output(
                query=query,
                algo_description=final_state.get("algo_description", ""),
                code_draft=final_state.get("code_draft", ""),
                diagram=final_state.get("diagram", ""),
                text_review=final_output.get("text_review", ""),
            )
            print_score(score)
        except Exception as e:
            print(f"[Judge] 评估失败: {e}")

    # ── 代码冒烟测试（可选）─────────────────────────────────────────
    smoke = None
    if run_test:
        print("\n[SmokeTest] 正在尝试运行生成的代码...")
        try:
            from .eval.metrics import run_code_smoke_test
            smoke = run_code_smoke_test(
                code=final_state.get("code_draft", ""),
                query=query,
                timeout=test_timeout,
            )
            _print_smoke_result(smoke)
        except Exception as e:
            print(f"[SmokeTest] 冒烟测试失败: {e}")

    # ── 保存输出到文件 ────────────────────────────────────────────
    _save_output(query, final_output, smoke=smoke)

    return final_output


def _print_final_output(final_output: dict, state: dict):
    """格式化打印三件套输出"""
    print("\n" + "="*60)
    print("📑 文字综述")
    print("="*60)
    print(final_output.get("text_review", "（无）"))

    print("\n" + "="*60)
    print("📊 Mermaid 流程图")
    print("="*60)
    print(final_output.get("diagram", "（无）"))

    print("\n" + "="*60)
    print("💻 代码骨架")
    print("="*60)
    code = final_output.get("code", "（无）")
    # 只打印前 80 行
    code_lines = code.split("\n")
    if len(code_lines) > 80:
        print("\n".join(code_lines[:80]))
        print(f"\n... （共 {len(code_lines)} 行，已截断显示前80行）")
    else:
        print(code)

    print("\n" + "="*60)
    score = state.get("score", 0.0)
    iterations = state.get("iteration", 0)
    print(f"✅ 完成 | Reviewer 评分: {score:.1f}/10 | 迭代次数: {iterations}")
    print("="*60)


def _print_smoke_result(smoke: dict):
    """打印冒烟测试结果"""
    status = "✓ 运行成功" if smoke["runnable"] else "✗ 运行失败"
    print(f"[SmokeTest] {status} | exit={smoke['exit_code']} | {smoke['duration']}s")
    if smoke.get("error"):
        print(f"[SmokeTest] 错误: {smoke['error']}")
    if smoke["stdout"]:
        print("[SmokeTest] stdout:")
        for line in smoke["stdout"].strip().splitlines()[-10:]:
            print(f"    {line}")
    if smoke["stderr"] and not smoke["runnable"]:
        print("[SmokeTest] stderr 末尾:")
        for line in smoke["stderr"].strip().splitlines()[-10:]:
            print(f"    {line}")


def _save_output(query: str, final_output: dict, smoke: dict | None = None):
    """将输出保存到 output/ 目录，生成结构清晰的 Markdown 报告"""
    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)

    safe_name = "".join(c if c.isalnum() or c in "-_ " else "_" for c in query[:50]).strip()
    base_path = output_dir / safe_name

    text_review = final_output.get("text_review", "").strip()
    diagram = final_output.get("diagram", "").strip()
    github_refs_md = final_output.get("github_refs_md", "").strip()

    # ── 综述 Markdown ─────────────────────────────────────────────
    with open(f"{base_path}_review.md", "w", encoding="utf-8") as f:
        f.write(f"# {query}\n\n")
        f.write("---\n\n")
        f.write("## 📑 文字综述\n\n")
        f.write(text_review)
        f.write("\n\n---\n\n")
        f.write("## 📊 算法流程图\n\n")
        f.write(diagram)
        if github_refs_md:
            f.write("\n\n---\n\n")
            f.write("## 🔗 GitHub 开源实现\n\n")
            f.write(github_refs_md)
        if smoke is not None:
            f.write("\n\n---\n\n")
            f.write("## 🧪 代码冒烟测试\n\n")
            status = "✅ 运行成功" if smoke["runnable"] else "❌ 运行失败"
            f.write(f"- **结果**: {status}\n")
            f.write(f"- **退出码**: `{smoke['exit_code']}`\n")
            f.write(f"- **耗时**: {smoke['duration']}s\n")
            if smoke.get("error"):
                f.write(f"- **错误**: {smoke['error']}\n")
            if smoke["stdout"]:
                f.write("\n### stdout\n\n```\n")
                f.write(smoke["stdout"].strip()[-1500:])
                f.write("\n```\n")
            if smoke["stderr"] and not smoke["runnable"]:
                f.write("\n### stderr\n\n```\n")
                f.write(smoke["stderr"].strip()[-1500:])
                f.write("\n```\n")
        f.write("\n")

    # ── 代码文件 ──────────────────────────────────────────────────
    with open(f"{base_path}_code.py", "w", encoding="utf-8") as f:
        f.write(final_output.get("code", ""))

    review_size = Path(f"{base_path}_review.md").stat().st_size
    print(f"\n💾 已保存：")
    print(f"   output/{safe_name}_review.md  ({review_size // 1024} KB)")
    print(f"   output/{safe_name}_code.py")


def run_survey(query: str, survey_type: str = "topic", base_paper: str = "",
               explicit_papers: list[str] | None = None):
    """
    运行 Survey 调研模式

    Args:
        query: 调研主题，如 "efficient Transformer attention mechanisms"
        survey_type: "topic"（领域综述）/ "followup"（基于某论文的后续工作）/ "curated"（指定论文清单）
        base_paper: followup 模式下的基础论文名，如 "LLaDA"
        explicit_papers: curated 模式下的论文清单（标题或 arXiv ID）
    """
    from .graph import get_survey_graph

    mode_label_map = {
        "followup": f"跟进研究 [{base_paper}]",
        "curated": f"精选对比 [{len(explicit_papers or [])} 篇]",
        "topic": "领域综述",
    }
    mode_label = mode_label_map.get(survey_type, "领域综述")

    print(f"\n{'='*60}")
    print(f"📚 PaperCoder Survey 模式")
    print(f"🔍 主题: {query}")
    print(f"📋 类型: {mode_label}")
    if survey_type == "curated" and explicit_papers:
        for i, p in enumerate(explicit_papers, 1):
            print(f"    [{i}] {p}")
    print(f"{'='*60}\n")

    graph = get_survey_graph()

    initial_state = {
        "query": query,
        "survey_type": survey_type,
        "base_paper": base_paper,
        "explicit_papers": explicit_papers or [],
        "pdf_path": "",
        "subtasks": [],
        "memory_context": "",
        "retrieved_docs": [],
        "paper_content": "",
        "algo_description": "",
        "pseudocode": "",
        "code_draft": "",
        "code_verification": {},
        "diagram": "",
        "github_refs": [],
        "draft_report": "",
        "feedback": "",
        "score": 0.0,
        "iteration": 0,
        "final_output": {},
    }

    config = {"configurable": {"thread_id": str(uuid.uuid4())}}

    try:
        final_state = graph.invoke(initial_state, config=config)
    except Exception as e:
        print(f"\n❌ 执行失败: {e}")
        import traceback
        traceback.print_exc()
        return None

    final_output = final_state.get("final_output", {})
    survey_text = final_output.get("text_review", "")

    # 打印
    print(f"\n{'='*60}\n📑 调研报告\n{'='*60}")
    print(survey_text[:3000])
    if len(survey_text) > 3000:
        print(f"\n... （共 {len(survey_text)} 字符，已截断显示）")

    # 保存
    _save_survey_output(query, survey_type, base_paper, final_output)
    return final_output


def _save_survey_output(query: str, survey_type: str, base_paper: str, final_output: dict):
    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)

    label_map = {
        "followup": f"followup_{base_paper}",
        "curated": "curated",
        "topic": "survey",
    }
    label = label_map.get(survey_type, "survey")
    safe_name = "".join(c if c.isalnum() or c in "-_ " else "_" for c in query[:40]).strip()
    filename = f"{label}_{safe_name}_survey.md"
    filepath = output_dir / filename

    survey_text = final_output.get("text_review", "")
    paper_list = final_output.get("paper_list", "")

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(f"# 调研报告：{query}\n\n")
        if base_paper:
            f.write(f"> 基础论文：{base_paper}\n\n")
        f.write("---\n\n")
        f.write(survey_text)
        if paper_list:
            f.write("\n\n---\n\n## 附录：发现的论文列表\n\n")
            f.write(paper_list)

    size = filepath.stat().st_size
    print(f"\n💾 已保存：output/{filename}  ({size // 1024} KB)")


def _interactive_menu() -> dict:
    """
    启动时交互菜单，返回运行参数字典。
    直接传了 query 参数时不会进入此流程。
    """
    print("\n" + "="*50)
    print("  PaperCoder — 论文精读与代码化理解助手")
    print("="*50)
    print("\n请选择模式：")
    print("  [1] 单篇精读   — 深度解读一篇论文，生成代码与流程图")
    print("  [2] 领域调研   — 开放主题自动发现多篇论文")
    print("  [3] 跟进调研   — 以某篇论文为基础，找后续优化工作")
    print("  [4] 精选综述   — 对指定的论文清单做对比分析")
    print()

    while True:
        choice = input("请输入编号 [1/2/3/4]：").strip()
        if choice in ("1", "2", "3", "4"):
            break
        print("  请输入 1、2、3 或 4")

    if choice == "1":
        print()
        query = input("论文标题 / arXiv ID（如 1706.03762）：").strip()
        if not query:
            print("未输入内容，退出。")
            sys.exit(0)

        # 尝试 arXiv 搜索，让用户从候选中确认
        query = _confirm_paper(query)
        pdf = input("\n本地 PDF 路径（直接回车跳过）：").strip()
        return {"mode": "single", "query": query, "pdf": pdf}

    elif choice == "2":
        print()
        query = input("调研主题（如 efficient Transformer attention）：").strip()
        if not query:
            print("未输入内容，退出。")
            sys.exit(0)
        return {"mode": "survey", "query": query, "followup": "", "papers": []}

    elif choice == "3":
        print()
        base = input("基础论文名（如 LoRA）：").strip()
        query = input("跟进方向（如 LoRA variants and improvements）：").strip()
        if not query:
            query = f"{base} variants and improvements"
        return {"mode": "survey", "query": query, "followup": base, "papers": []}

    else:  # choice == "4"
        print()
        query = input("综述主题（用于定位对比维度，如 efficient attention）：").strip()
        if not query:
            print("未输入内容，退出。")
            sys.exit(0)
        print("\n请输入论文清单（每行一篇，标题或 arXiv ID，空行结束）：")
        papers = []
        while True:
            line = input().strip()
            if not line:
                break
            papers.append(line)
        if not papers:
            print("未输入任何论文，退出。")
            sys.exit(0)
        return {"mode": "survey", "query": query, "followup": "", "papers": papers}


def _confirm_paper(query: str) -> str:
    """
    用 arXiv 搜索 query，若有多个候选则让用户选择，返回确认后的标题。
    精确匹配 arXiv ID 时直接跳过。
    """
    import re
    # 已经是精确 arXiv ID，不需要确认
    if re.search(r"(?:arxiv[:\s]*)?\d{4}\.\d{4,5}", query, re.I):
        return query

    print(f"\n正在搜索 arXiv：{query} ...")
    try:
        import arxiv
        results = list(arxiv.Client().results(
            arxiv.Search(query=query, max_results=5, sort_by=arxiv.SortCriterion.Relevance)
        ))
    except Exception as e:
        print(f"  arXiv 搜索失败（{e}），将直接使用原始输入继续。")
        return query

    if not results:
        print("  未找到相关论文，将直接使用原始输入继续。")
        return query

    # 只有一条且标题完全匹配，直接用
    if len(results) == 1:
        print(f"  找到：{results[0].title}")
        return results[0].title

    print("\n找到以下候选论文：")
    for i, p in enumerate(results, 1):
        aid = p.entry_id.split("/")[-1]
        print(f"  [{i}] {p.title}  ({str(p.published.date())[:4]})  [{aid}]")
    print(f"  [0] 以上都不对，直接用原始输入继续")
    print()

    while True:
        sel = input(f"请选择编号 [0-{len(results)}]：").strip()
        if sel == "0":
            return query
        if sel.isdigit() and 1 <= int(sel) <= len(results):
            chosen = results[int(sel) - 1]
            print(f"  已选择：{chosen.title}")
            return chosen.title
        print(f"  请输入 0 到 {len(results)} 之间的数字")


def main():
    parser = argparse.ArgumentParser(
        description="PaperCoder — 论文精读与代码化理解助手",
        add_help=True,
    )
    parser.add_argument("query", nargs="?", default="", help="论文标题 / 研究主题（留空则进入交互菜单）")
    parser.add_argument("--pdf", default="", help="本地 PDF 路径（单篇模式）")
    parser.add_argument("--no-judge", action="store_true", help="跳过 LLM-as-Judge 评估")
    parser.add_argument("--run-test", action="store_true",
                        help="单篇模式：子进程实跑生成的代码骨架，验证可运行性（需要 torch 环境）")
    parser.add_argument("--test-timeout", type=int, default=30, metavar="SEC",
                        help="冒烟测试的子进程超时秒数（默认 30）")
    parser.add_argument("--survey", action="store_true", help="启用多论文调研综述模式")
    parser.add_argument("--followup", default="", metavar="BASE_PAPER",
                        help="跟进模式：指定基础论文名，查找其后续优化工作")
    parser.add_argument("--papers", default="", metavar="LIST",
                        help="curated 模式：用 | 分隔的论文清单，如 'Transformer|BERT|1706.03762'")
    args = parser.parse_args()

    # ── 无参数启动 → 交互菜单 ────────────────────────────────────
    if not args.query:
        params = _interactive_menu()
        if params["mode"] == "single":
            run(query=params["query"], pdf_path=params["pdf"], run_judge=True,
                run_test=args.run_test, test_timeout=args.test_timeout)
        else:
            papers = params.get("papers") or []
            if papers:
                survey_type = "curated"
            elif params["followup"]:
                survey_type = "followup"
            else:
                survey_type = "topic"
            run_survey(
                query=params["query"],
                survey_type=survey_type,
                base_paper=params["followup"],
                explicit_papers=papers,
            )
        return

    # ── 直接传参启动（原有行为保留）────────────────────────────────
    if args.papers:
        papers = [p.strip() for p in args.papers.split("|") if p.strip()]
        run_survey(query=args.query, survey_type="curated", explicit_papers=papers)
    elif args.survey or args.followup:
        survey_type = "followup" if args.followup else "topic"
        run_survey(query=args.query, survey_type=survey_type, base_paper=args.followup)
    else:
        run(query=args.query, pdf_path=args.pdf, run_judge=not args.no_judge,
            run_test=args.run_test, test_timeout=args.test_timeout)


if __name__ == "__main__":
    main()
