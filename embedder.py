import numpy as np
from openai import OpenAI

from config import API_BASE_URL, API_KEY, EMBEDDING_MODEL
from minitypes import Matrix, Vector


client = OpenAI(
    api_key=API_KEY,
    base_url=API_BASE_URL,
)


def embed_text(text: str) -> Vector:
    """把单段文本转换为 embedding 向量。"""

    if not text.strip():
        raise ValueError("text must not be empty")

    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=text,
    )

    embedding = response.data[0].embedding

    return np.asarray(
        embedding,
        dtype=np.float32,
    )


def embed_texts(texts: list[str]) -> Matrix:
    """批量把多段文本转换为 embedding 矩阵。"""

    if not texts:
        raise ValueError("texts must not be empty")

    if any(not text.strip() for text in texts):
        raise ValueError("texts must not contain empty text")

    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=texts,
    )

    embeddings = [
        item.embedding
        for item in response.data
    ]

    return np.asarray(
        embeddings,
        dtype=np.float32,
    )
#不同 Embedding 模型即使输出维度一样，也不代表它们处在同一个向量空间里。

#TopK 是为了提高相关信息召回率，并给 LLM 提供更完整上下文；但 K 过大会引入噪声和 Token 成本，所以需要根据数据和效果调参。