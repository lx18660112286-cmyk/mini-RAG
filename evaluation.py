"""评测层：用固定考卷 + 客观指标证明优化有效。

核心方法：A/B 对照实验——同一份索引、同一批考卷，
唯一变量是 rerank 开关。指标提升即证明有效，成本代价一并量化。
"""
import time                                   # perf_counter 计时（比 time.time 精度更高，专测耗时）

from config import CANDIDATE_K, TOP_K         # 粗排候选池大小 / 最终入选上限
from context import select_results            # 三道闸门（Pipeline B 的选片环节）
from golden import GOLDEN                     # 固定考卷
from rag import MiniRAG                       # 被评测的 RAG 主流程
from reranker import rerank                   # 精排器（Pipeline B 的变量所在）
from minitypes import SearchResult            # 检索结果类型


def is_relevant(chunk_text: str, keywords: list[str]) -> bool:
    """判断一条 chunk 是否命中任一要点关键词（相关性的近似判定）。"""

    text = chunk_text.lower()                 # 统一小写：英文关键词匹配不受大小写干扰，中文天然无大小写
    return any(                               # 任一关键词命中即算相关
        keyword.lower() in text               # 关键词也转小写，再在 chunk 文本里找
        for keyword in keywords               # 遍历该题的全部要点
    )


def coverage_at_k(results: list[SearchResult], keywords: list[str], k: int) -> float:
    """Coverage@K：前 K 条 chunk 覆盖了多少比例的答案要点。"""

    if not keywords:                          # 空考卷约定：没有要点要覆盖
        return 1.0                            #   视为满分，避免除零

    top_text = "".join(                       # 前 K 条的文本拼成一大段
        result.chunk.text                     #   只看入选的 chunk
        for result in results[:k]             #   截取前 K 条（k = TOP_K）
    ).lower()                                 # 统一小写，和 is_relevant 同一套匹配规则

    hits = sum(                               # 数命中的要点个数
        1                                     #   命中一个记 1
        for keyword in keywords               #   遍历要点
        if keyword.lower() in top_text        #   该要点出现在前 K 条文本里
    )

    return hits / len(keywords)               # 覆盖率 = 命中要点数 / 要点总数（0.0 ~ 1.0）


def mrr(results: list[SearchResult], keywords: list[str]) -> float:
    """MRR 单题得分：第一个相关 chunk 的排名倒数（排名从 1 数起）。"""

    for rank, result in enumerate(results, start=1):  # rank 从 1 开始：第 1 名 → 1/1=1.0
        if is_relevant(result.chunk.text, keywords):  # 找到第一个相关的 chunk
            return 1.0 / rank                          # 排名越靠前分越高：第1名1.0、第3名0.33

    return 0.0                                    # 一个相关的都没有 → 0 分（最差）


def evaluate(rag: MiniRAG, use_rerank: bool) -> dict:
    """跑完整个 golden 集，返回指标汇总。

    唯一变量 = use_rerank：
    - False：基线 Pipeline A —— 粗排直接取前 TOP_K（纯余弦分数排序）
    - True：变体 Pipeline B —— 精排 + 三道闸门选片
    """

    total_coverage = 0.0                      # Coverage 累加器
    total_mrr = 0.0                           # MRR 累加器
    start = time.perf_counter()               # 计时起点（不含索引时间——索引不属于被测管线）

    for item in GOLDEN:                       # 逐道题跑
        question = item["question"]           # 题目
        keywords = item["expected_keywords"]  # 该题的答案要点

        candidates = rag.retrieve(            # 粗排召回（两条管线共用这一步——它不是变量）
            question=question,
            top_k=CANDIDATE_K,
        )

        if use_rerank:                        # Pipeline B：精排 + 三道闸门
            reranked = rerank(
                query=question,
                results=candidates,
            )
            final = select_results(results=reranked)  # 配置默认值：阈值/预算/TOP_K
        else:                                 # Pipeline A：基线，粗排序直接截取
            final = candidates[:TOP_K]

        total_coverage += coverage_at_k(final, keywords, TOP_K)  # 该题覆盖率
        total_mrr += mrr(final, keywords)                        # 该题 MRR

    elapsed = time.perf_counter() - start     # 总耗时（检索+精排，不含索引）
    n = len(GOLDEN)                           # 题目总数
    llm_calls = n * CANDIDATE_K if use_rerank else 0  # 成本核算：精排每题打 CANDIDATE_K 次分，基线不调 LLM

    return {                                  # 汇总指标
        "coverage": total_coverage / n,       # 平均覆盖率
        "mrr": total_mrr / n,                 # 平均 MRR
        "耗时秒": round(elapsed, 1),           # 总耗时
        "llm调用次数": llm_calls,              # 总调用次数（成本）
    }


def main() -> None:
    """评测入口：建索引 → 跑 A/B 两条管线 → 打印对照表。"""

    rag = MiniRAG()                           # 全新实例，保证两条管线用同一份索引
    for path in ("documents/redis.md", "documents/redis.txt"):  # 索引知识库 + 无关噪声文档
        rag.index_document(path)              # 一次性建好，后面不再动（控制变量）

    baseline = evaluate(rag, use_rerank=False)  # Pipeline A：基线
    variant = evaluate(rag, use_rerank=True)    # Pipeline B：变体（唯一变量=rerank）

    # ---- 打印对照表 ----
    print(f"{'指标':<12}{'基线(粗排Top3)':>16}{'加精排+闸门':>14}{'差值':>10}")
    print("-" * 56)
    for key in ("coverage", "mrr"):           # 质量指标：看差值方向
        diff = variant[key] - baseline[key]   # 提升（正数=变体更好）
        print(f"{key:<12}{baseline[key]:>16.3f}{variant[key]:>14.3f}{diff:>+10.3f}")
    for key in ("耗时秒", "llm调用次数"):       # 成本指标：看代价
        diff = variant[key] - baseline[key]
        print(f"{key:<12}{baseline[key]:>16}{variant[key]:>14}{diff:>+10}")
    print("-" * 56)
    print("结论 = 指标提升 + 成本代价，两个数字一起看才算证明")


if __name__ == "__main__":                    # 直接运行本文件才评测，被 import 时不执行
    main()
