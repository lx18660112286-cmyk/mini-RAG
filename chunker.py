"""把 Document 切成 Chunk。第一版：固定字符长度 + overlap。"""
from minitypes import Chunk, Document


def split_document(
    doc: Document,
    chunk_size: int = 100,
    overlap: int = 40,
    start_chunk_id: int = 0,
) -> list[Chunk]:
    """按固定字符长度 + overlap 切分单篇文档。

    规则：
    - chunk_size > 0
    - 0 <= overlap < chunk_size
    - step = chunk_size - overlap
    - 最后一块不足 chunk_size 时原样保留
    - 当前块已经覆盖到文档末尾时停止，避免生成纯重复尾块
    """

    # 1. 参数校验
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")

    if overlap < 0:
        raise ValueError("overlap must be greater than or equal to 0")

    if overlap >= chunk_size:
        raise ValueError("overlap must be less than chunk_size")

    # loader 正常情况下已经拦截空文档，
    # 这里保留一个防御性判断也可以。
    if not doc.text:
        return []

    # 2. 计算滑动步长
    step = chunk_size - overlap

    chunks: list[Chunk] = []

    start = 0
    index = 0
    text_length = len(doc.text)

    # 3. 滑动窗口切分
    while start < text_length:
        # 当前 chunk 实际结束位置不能超过文档末尾
        end = min(start + chunk_size, text_length)

        piece = doc.text[start:end]

        chunks.append(
            Chunk(
                id=start_chunk_id + index,
                doc_id=doc.id,
                text=piece,
                index=index,
                source=doc.source,
            )
        )

        # 当前 chunk 已经覆盖到文档末尾，
        # 不再因为 overlap 产生纯重复尾块
        if end == text_length:
            break

        start += step
        index += 1

    return chunks

#RAG 的 Chunk 不要求长度固定成 chunk_size，chunk_size 是上限，不是必须达到的长度。

"""chunk_size过大：
一个 Chunk 里塞了太多主题，语义会变得很混杂；

用户的问题可能只对应其中一小段，Embedding 却代表整大块内容，导致检索不够精准；

召回后塞进 Prompt 的 Context 很长，浪费 Token；

可能挤占模型上下文窗口；

大块里真正相关的信息可能被大量无关内容淹没；

后续 Rerank、引用定位也更困难。"""

"""chunk_size过小：
Chunk 数量暴增；

Embedding 次数增加；

向量存储量增加；

检索结果更碎；

语义上下文容易被切断；

TopK 里可能全是零散片段；

最终 Context 需要拼很多块才能恢复完整意思"""