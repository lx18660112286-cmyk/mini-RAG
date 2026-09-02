from dataclasses import dataclass

from minitypes import Chunk, Matrix, Vector


@dataclass
class VectorItem:
    """向量库中的一条记录。"""

    chunk: Chunk
    vector: Vector


class InMemoryVectorStore:
    """最简单的内存向量库。

    第一版只负责保存 Chunk 和对应的 Vector。
    不负责计算相似度，也不负责排序检索。
    """

    def __init__(self) -> None:
        self._items: list[VectorItem] = []

    def add(self, chunk: Chunk, vector: Vector) -> None:
        """添加单个 Chunk 及其向量。"""

        self._items.append(
            VectorItem(
                chunk=chunk,
                vector=vector,
            )
        )

    def add_many(self, chunks: list[Chunk], vectors: Matrix) -> None:
        """批量添加多个 Chunk 及其向量。"""

        if len(chunks) != len(vectors):
            raise ValueError(
                f"chunks and vectors length mismatch: "
                f"{len(chunks)} != {len(vectors)}"
            )
#向量库里保存的不是孤立的向量，而是 Chunk 和 Vector 的绑定关系。
        for chunk, vector in zip(chunks, vectors):
            self.add(chunk, vector)

    def get_all(self) -> list[VectorItem]:
        """返回当前向量库中的所有记录。"""

        return self._items.copy()

    def __len__(self) -> int:
        """返回向量库中记录数量。"""

        return len(self._items)
