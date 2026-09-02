import re
#导入正则表达式模块
from llm import generate_answer
from logger import get_logger
from minitypes import SearchResult
from resilience import with_retry   # 外部依赖防护：重试 + 降级

logger = get_logger("reranker")

DEFAULT_SCORE = 0.0  # LLM 输出解析失败时的兜底分


def _build_score_prompt(query: str, chunk_text: str) -> str:
    """构造让 LLM 给单条候选打分的 prompt。"""

    return f"""你是一个检索相关性评分器。请评估"文档片段"对"用户问题"的相关程度。

用户问题：
{query}

文档片段：
{chunk_text}

评分标准（0~10 的整数）：
- 0~2：完全无关
- 3~5：话题沾边，但没有回答问题所需的信息
- 6~8：包含回答问题的关键信息
- 9~10：直接、完整地回答了问题

只输出一个 0~10 的整数，不要输出任何其他文字。"""


def _parse_score(raw: str) -> float:
    """解析 LLM 输出的分数。

    LLM 输出不可信（可能带"7分"、"7/10"、换行等），
    用正则提取第一个数字，失败时返回兜底低分。
    """

    match = re.search(r"\d+(?:\.\d+)?", raw)

    if match is None:
        logger.warning(
            "rerank | 分数解析失败: %r，使用兜底分 %.1f",
            raw,
            DEFAULT_SCORE,
        )
        return DEFAULT_SCORE

    score = float(match.group())

    # 夹到 [0, 10] 区间，防止 LLM 输出 99 这种离谱值
    return max(0.0, min(10.0, score))


def rerank(
    query: str,
    results: list[SearchResult],
) -> list[SearchResult]:
    """用 LLM 对粗排候选逐一精排打分，返回按新分数降序的结果。"""

    if not query.strip():
        raise ValueError("query must not be empty")

    if not results:        # 如果 results 是空列表（或 None）
        return []           # 直接返回空列表，不继续执行

    reranked: list[SearchResult] = []   # 创建一个空列表，用来装精排后的结果
    for result in results:
        prompt = _build_score_prompt(
            query=query,
            chunk_text=result.chunk.text,
        )

        raw = with_retry(                       # 包上重试+降级防护
            lambda: generate_answer(prompt),    # 无参 callable：把带参调用包成 lambda
            what=f"rerank打分 chunk={result.chunk.id}",  # 日志里能定位到具体哪条 chunk 出的问题
            fallback="",                        # 耗尽 → 返回空串 → _parse_score("") = 0 分
        )                                       # 两级防线会师：重试兜底 → 解析兜底 → 该条沉底
        score = _parse_score(raw)

        # 构造新的 SearchResult，不原地修改旧对象，
        # 调用方仍可保留粗排结果做对照
        reranked.append(
            SearchResult(
                chunk=result.chunk,
                score=score,
            )
        )

        # 精排观测核心：粗排→精排的分数变化一目了然，
        # 排序翻转（粗排第一被精排打到第 5）直接暴露在这里
        logger.info(
            "rerank | chunk=%s | 粗排 %.4f → 精排 %.1f | raw=%r",
            result.chunk.id,
            result.score,
            score,
            raw,
        )

    reranked.sort(
        key=lambda result: result.score,
        reverse=True,
    )

    return reranked
