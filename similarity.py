import numpy as np

from minitypes import Vector


def cosine_similarity(a: Vector, b: Vector) -> float:
    """计算两个向量的余弦相似度。

    cosine similarity = dot(a, b) / (norm(a) * norm(b))

    返回值越接近 1，通常表示两个向量方向越接近，语义越相似。
    """

    # 1. 检查维度是否一致
    if a.shape != b.shape:
        raise ValueError(
            f"vector shape mismatch: {a.shape} != {b.shape}"
        )

    # 2. 计算向量长度
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    # 3. 防止零向量导致除以 0
    if norm_a == 0 or norm_b == 0:
        raise ValueError("zero vector is not allowed")

    # 4. 点积 / 长度乘积
    score = np.dot(a, b) / (norm_a * norm_b)

    return float(score)
#Embedding 的方向更像是在表达语义，余弦相似度就是在比较语义方向是否接近。