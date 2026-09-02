"""MiniRAG 的全局数据契约。

只定义类型，不放任何业务逻辑。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt


# TODO 1: 定义两个类型别名（把 ... 换成真实类型）

# Python 3.12+ 现代写法
type Vector = npt.NDArray[np.float32]  # 单个向量，一维
type Matrix = npt.NDArray[np.float32]  # 一批向量，二维
#Vector 的“一维”和 Matrix 的“二维”只是我们的业务语义，目前这个类型声明本身没有强制 shape。
#为什么我们这里用 Vector 类型别名，而不是直接在每个函数里都写 npt.NDArray[np.float32]？
#减少代码冗余、区分口头协议上的维度、为将来的类型检查做准备
@dataclass
class Document:
    """一篇原始文档，由 loader 产出。"""

    # TODO 2: 补充 3 个字段及其类型注解
    id: str
    text: str
    source: str


@dataclass
class Chunk:
    """文档切分后的一段文本，由 chunker 产出。"""

    # TODO 3: 补充 4 个字段及其类型注解
    id: str
    doc_id: str
    text: str
    index: int
    source: str

#Chunk.id：这个 Chunk 自己的唯一标识。例如系统里所有 Chunk 中，它是 id=7。以后做数据库存储、删除、更新、引用某个 Chunk 时会用它。

#Chunk.doc_id：这个 Chunk 属于哪篇 Document。例如 doc_id=1，表示它来自 Document(id=1)。

#Chunk.index：这个 Chunk 在所属文档里的顺序位置。例如 index=3，表示它是这篇文档切出来的第 4 块（如果从 0 开始计数）。


#Chunk 里冗余保存 source，好处确实是：检索到 Chunk 后，可以直接拿到文件名/路径，不需要再通过 doc_id 去查 Document。冗余字段通常是在用“存储空间和一致性成本”换“查询方便和读取性能”。主要代价是：

#1. 数据重复
#Document 里有 source
#Chunk 里也有 source

#2. 一致性问题
#如果文件改名：
#redis.md → redis-guide.md

#Document.source 更新了
#但 Chunk.source 如果没同步更新
#就会出现脏数据

#3. 更新成本更高
#一篇 Document 有 1000 个 Chunk，
#source 修改时可能要同步修改 1000 条 Chunk
@dataclass
class SearchResult:
    """一次检索命中的结果，由 retriever 产出。"""


    # TODO 4: 补充 2 个字段及其类型注解
    chunk: Chunk
    score: float



#SearchResult 里直接放：

#chunk: Chunk
#score: float


#chunk: Chunk 比 把 text/source/index/doc_id 再抄一遍更合适，主要有三个好处：

#复用已有数据结构
#Chunk 已经包含这次检索命中的知识内容和来源信息，所以不需要在 SearchResult 里重复定义。

#减少冗余和不一致
#如果 SearchResult 自己再保存 text/source，以后 Chunk 结构变化了，两个地方都要改，很容易不一致。

#保留完整 Chunk 信息
#后面不只是要 text，还可能需要：

#chunk.id

#chunk.doc_id

#chunk.index

#chunk.source

#用 chunk: Chunk 可以一次性保留这些信息。