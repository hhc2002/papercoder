"""
LLM-as-Judge 评估模块
对最终输出进行自动化质量评估
支持单次评估和消融实验
"""
from pydantic import BaseModel, Field
from langchain_core.messages import SystemMessage, HumanMessage

from ..llm_factory import get_llm


class JudgeScore(BaseModel):
    # CoT：先写推理，再填分数，强制 LLM 给出依据后才能给分
    reasoning: str = Field(description=(
        "逐维度评审推理过程，必须在打分前完成。"
        "格式：[算法] 指出具体准确/缺失之处 → [代码] 结构/注释/TODO分析 → [流程图] 节点边逻辑分析 → [报告] 分析深度/独到见解分析。"
        "150-250字，有具体依据，不能泛泛而谈。"
    ))
    algo_accuracy: float = Field(description="算法理解准确性 0-10，基于上方推理得出", ge=0, le=10)
    code_quality: float = Field(description="代码骨架质量 0-10，基于上方推理得出", ge=0, le=10)
    diagram_logic: float = Field(description="流程图逻辑性 0-10，基于上方推理得出", ge=0, le=10)
    report_quality: float = Field(description=(
        "报告分析质量 0-10，基于上方推理得出。"
        "评估：是否有超出检索摘要的深度分析（方法对比、实现要点、局限性）；"
        "结构是否完整；是否有具体依据而非泛泛而谈。"
        "注意：若报告仅是对检索内容的重新排版，得分不超过5。"
    ), ge=0, le=10)
    overall: float = Field(
        description="综合评分 = algo×0.35 + code×0.30 + diagram×0.20 + report×0.15，自行计算后填入",
        ge=0, le=10
    )
    feedback: str = Field(description="针对推理中发现的问题给出改进建议")
    strengths: str = Field(description="主要优点")


JUDGE_SYSTEM = """你是一位客观公正的技术评审专家，负责评估论文精读系统的输出质量。

评分流程（必须严格遵守）：
1. 先在 reasoning 字段写出逐维度的分析依据，引用具体内容作为证据
2. 基于 reasoning 中的依据填写各维度分数，不允许跳过推理直接打分
3. overall = algo×0.35 + code×0.30 + diagram×0.20 + report×0.15，自行计算

报告质量（report_quality）评分重点：
- 高分（8-10）：有独立的方法对比分析、具体的实现要点、有洞察力的局限性讨论
- 中分（5-7）：结构完整但分析浅，或部分章节有深度
- 低分（1-4）：主要是对检索摘要的重新排版，缺乏合成分析

评分要客观可重复，同样的输入应得到相近的分数。"""

JUDGE_PROMPT = """评估以下论文精读结果的质量：

论文标题：{query}

--- Coder 输出 ---
算法描述：{algo_description}
代码骨架（前1500字）：{code_draft}
Mermaid 图：{diagram}

--- Reporter 输出 ---
文字综述（前1500字）：{text_review}

请先在 reasoning 字段完成逐维度分析（含报告质量分析），再填写分数。"""


def evaluate_output(
    query: str,
    algo_description: str,
    code_draft: str,
    diagram: str,
    text_review: str,
) -> JudgeScore:
    """对单次输出进行 LLM-as-Judge 评估（CoT：先推理再打分）"""
    llm = get_llm()

    try:
        structured_llm = llm.with_structured_output(JudgeScore)
        score: JudgeScore = structured_llm.invoke([
            SystemMessage(content=JUDGE_SYSTEM),
            HumanMessage(content=JUDGE_PROMPT.format(
                query=query,
                algo_description=algo_description[:1000],
                code_draft=code_draft[:1500],
                diagram=diagram[:600],
                text_review=text_review[:1500],
            )),
        ])
        print(f"[Judge] CoT 推理：{score.reasoning[:100]}...")
        return score
    except Exception as e:
        print(f"[Judge] 评估失败: {e}")
        return JudgeScore(
            reasoning=f"评估失败: {e}",
            algo_accuracy=0, code_quality=0, diagram_logic=0, report_quality=0,
            overall=0, feedback=f"评估失败: {e}", strengths=""
        )


def print_score(score: JudgeScore):
    """格式化打印评分结果"""
    print("\n" + "="*50)
    print("LLM-as-Judge 评估报告")
    print("="*50)
    print(f"[CoT 推理]\n{score.reasoning}\n")
    print(f"算法理解准确性:  {score.algo_accuracy:.1f}/10  (×0.35)")
    print(f"代码骨架质量:    {score.code_quality:.1f}/10  (×0.30)")
    print(f"流程图逻辑性:    {score.diagram_logic:.1f}/10  (×0.20)")
    print(f"报告分析质量:    {score.report_quality:.1f}/10  (×0.15)")
    print(f"{'─'*30}")
    print(f"综合评分:        {score.overall:.1f}/10")
    print(f"\n优点: {score.strengths}")
    print(f"改进建议: {score.feedback}")
    print("="*50)
