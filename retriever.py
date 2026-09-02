from config import CANDIDATE_K, TOP_K
from embedder import embed_text
from logger import get_logger
from minitypes import SearchResult
from similarity import cosine_similarity
from vectorstore import InMemoryVectorStore

logger = get_logger("retriever")


def retrieve(
    query: str,
    store: InMemoryVectorStore,
    top_k: int = TOP_K,
) -> list[SearchResult]:
    """根据用户问题，从向量库中检索最相关的 TopK Chunk。"""

    if not query.strip():
        raise ValueError("query must not be empty")

    if top_k <= 0:
        raise ValueError("top_k must be greater than 0")

    items = store.get_all()

    if not items:
        return []

    query_vector = embed_text(query)

    results: list[SearchResult] = []

    for item in items:
        score = cosine_similarity(
            query_vector,
            item.vector,
        )

        results.append(
            SearchResult(
                chunk=item.chunk,
                score=score,
            )
        )

    results.sort(
        key=lambda result: result.score,
        reverse=True,
    )

    logger.info(
        "retrieve | query=%r | 库内=%d 条 | 最高分=%.4f",
        query,
        len(items),
        results[0].score if results else 0.0,
    )
    # DEBUG: 完整分数分布，判断"库未覆盖"还是"排序问题"的关键证据
    logger.debug(
        "retrieve | 分数分布: %s",
        [f"{r.score:.4f}" for r in results[:CANDIDATE_K]],
    )

    return results[:top_k]
