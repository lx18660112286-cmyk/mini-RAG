# ========== 导入模块（依赖注入） ==========
from chunker import split_document          # 文档分块器：把长文档切成小块（chunk）
from config import CANDIDATE_K, CHUNK_SIZE, OVERLAP, TOP_K  # 全局配置：粗排数量/块大小/重叠长度/最终返回条数
from context import build_context, select_results  # 选片器（三道闸门过滤）+ 上下文拼装
from embedder import embed_texts            # 文本嵌入：把文本转成向量
from llm import generate_answer             # LLM 调用：生成最终回答（也用于精排打分）
from loader import load_document            # 文档加载器：读取文件为 Document 对象
from logger import get_logger
from minitypes import Chunk, SearchResult   # 核心数据结构：文档块、检索结果
from prompt import build_prompt             # Prompt 构造器：问题+上下文 → 提示词
from reranker import rerank                 # 精排器：LLM 逐条打分重新排序
from resilience import with_retry           # 外部依赖防护：重试 + 降级
from retriever import retrieve              # 粗排检索器：向量相似度召回候选
from vectorstore import InMemoryVectorStore # 内存向量库：存向量并支持相似度查询

logger = get_logger("rag")


class MiniRAG:
    """MiniRAG 主流程编排器。

    负责把 loader、chunker、embedder、vectorstore、
    retriever、reranker、context、prompt、llm 串起来。
    """

    def __init__(self) -> None:                            # 构造函数：初始化 RAG 实例
        self.store = InMemoryVectorStore()                 # 创建内存向量库实例（所有文档向量都存这里）
        self._next_doc_id = 1                              # 自增文档 ID 计数器：每篇文档唯一编号
        self._next_chunk_id = 1                            # 自增分块 ID 计数器：每个 chunk 唯一编号

    def index_document(self, path: str) -> list[Chunk]:    # 索引单篇文档：加载→分块→嵌入→入库，返回所有 chunk
        """加载并索引单篇文档。"""

        doc = load_document(                               # 调用 loader：按路径读取文件
            path=path,                                     #   传入文件路径
            doc_id=self._next_doc_id,                      #   分配当前文档 ID（自增计数器当前值）
        )

        self._next_doc_id += 1                             # 文档 ID 自增，为下一篇文档做准备

        chunks = split_document(                           # 调用 chunker：把整篇文档切成多个小块
            doc=doc,                                       #   传入已加载的文档
            chunk_size=CHUNK_SIZE,                         #   每块目标大小（来自配置，如 500 字符）
            overlap=OVERLAP,                               #   相邻块之间的重叠长度（保留上下文连贯性）
            start_chunk_id=self._next_chunk_id,            #   第一个 chunk 的起始 ID（保证全局唯一）
        )

        self._next_chunk_id += len(chunks)                 # 计数器累加本次产生的块数，供下次索引使用

        if not chunks:                                     # 如果切分结果为空（比如空文档）
            return []                                      #   直接返回空列表，跳过后续嵌入/入库

        texts = [chunk.text for chunk in chunks]           # 提取所有 chunk 的纯文本，凑成一个列表
        vectors = embed_texts(texts)                       # 调用 embedder：把文本列表批量转成向量列表

        self.store.add_many(                               # 调用向量库：批量写入
            chunks=chunks,                                 #   原始 chunk 对象列表
            vectors=vectors,                               #   对应的向量列表（顺序与 chunks 一一对应）
        )

        return chunks                                      # 返回本次索引出的 chunk 列表（可作调试/统计用）

    def retrieve(self, question: str, top_k: int = TOP_K) -> list[SearchResult]:  # 只做粗排检索（调试用入口）
        """只粗排检索，不精排、不选片、不生成答案。方便调试。"""

        return retrieve(                                   # 调用 retriever：按向量相似度召回
            query=question,                                #   用户问题作为查询
            store=self.store,                              #   在自建的向量库中检索
            top_k=top_k,                                   #   返回前 top_k 条最相似的（默认取配置 TOP_K）
        )

    def ask(self, question: str, top_k: int = TOP_K) -> str:  # 核心问答入口：完整 RAG 流水线，返回答案文本
        """基于知识库回答问题。

        两阶段检索 + 动态选片：
        粗排召回（Recall）→ 精排打分（Precision）→ 三道闸门选片。
        """

        # 1. Query → CANDIDATE_K 条粗排候选
        candidates = self.retrieve(                        # 第一阶段：粗排召回
            question=question,                             #   用用户问题做查询
            top_k=CANDIDATE_K,                             #   召回 CANDIDATE_K 条候选（比最终 top_k 多，留足精排余量）
        )

        if not candidates:                                 # 如果一条候选都没召回
            return "没有在知识库中找到相关信息。"              #   直接返回兜底文案，不浪费 LLM 调用

        # 2. 候选 → 精排后的 SearchResult[]
        reranked = rerank(                                 # 第二阶段：LLM 精排
            query=question,                                #   把用户问题传给评分器
            results=candidates,                            #   对粗排的候选逐条打分
        )

        # 3. 三道闸门：质量过滤 → 预算装填 → top_k 上限
        #    注意：空判断对象从"候选"变成了"入选结果"——
        #    有候选但全被 threshold 剔掉时，也要走兜底文案
        results = select_results(                          # 第三阶段：动态选片（三道闸门过滤）
            results=reranked,                              #   输入精排后的结果
            top_k=top_k,                                   #   最终最多保留 top_k 条
        )

        if not results:                                    # 如果过滤后一条都不剩（分数全不达标）
            return "没有在知识库中找到相关信息。"              #   同样返回兜底文案

        # 4. SearchResult[] → Context
        context = build_context(results)                   # 第四阶段：把入选结果拼成上下文文本块

        # 5. Question + Context → Prompt
        prompt = build_prompt(                             # 第五阶段：构造提示词
            question=question,                             #   用户原始问题
            context=context,                               #   拼接好的参考上下文
        )

        # DEBUG: 发给 LLM 的完整现场，排生成端问题的第一证据
        logger.debug("ask | prompt 全文:\n%s", prompt)

        # 6. Prompt → Answer
        answer = with_retry(                               # 包上重试+降级防护
            lambda: generate_answer(prompt),               # 无参 callable
            what="生成答案",                                # 日志动作名
            fallback="抱歉，AI 服务暂时不可用，请稍后再试。",   # 答案不能编造 → 明确告知失败
        )                                                  # 与 rerank 的区别：这里兜底是"诚实的话术"而非假数据

        logger.info(
            "ask | 完成 | 入选=%d 条 | 答案 %d 字",
            len(results), len(answer),
        )

        return answer
