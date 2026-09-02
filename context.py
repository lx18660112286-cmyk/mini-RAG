# ========== 导入模块 ==========
from config import CONTEXT_CHAR_BUDGET, SCORE_THRESHOLD, TOP_K  # 从配置读取：上下文字符预算/分数及格线/最大返回条数
from logger import get_logger
from minitypes import SearchResult  # 检索结果数据结构（chunk + score）

logger = get_logger("context")


def select_results(
    results: list[SearchResult],             # 输入：精排后的候选结果列表
    top_k: int = TOP_K,                      # 闸门3参数：最多返回多少条（默认取配置 TOP_K）
    score_threshold: float = SCORE_THRESHOLD,  # 闸门2参数：分数及格线，低于此分一票否决
    char_budget: int = CONTEXT_CHAR_BUDGET,  # 闸门3参数：上下文总字符预算，防止 prompt 超长
) -> list[SearchResult]:                     # 返回：经过三道闸门筛选后的入选结果
    """三道闸门选片：质量过滤 → 预算贪心装填 → top_k 硬上限。

    入选条数是动态的：知识库覆盖好就多装，没覆盖就宁可返回空。
    """

    # ---- 闸门0：参数校验（防御式编程，非法参数早暴露） ----
    if top_k <= 0:                           # top_k 必须为正数
        raise ValueError("top_k must be greater than 0")  # 非法则抛异常，不继续执行

    if char_budget <= 0:                     # 字符预算必须为正数
        raise ValueError("char_budget must be greater than 0")  # 非法则抛异常

    if not 0 <= score_threshold <= 10:       # 及格线必须是 0~10 之间的数（精排分数范围）
        raise ValueError("score_threshold must be in [0, 10]")  # 越界则抛异常

    if not results:                          # 输入为空列表
        return []                            # 直接返回空，不浪费计算

    logger.info(
        "select | 候选=%d | 阈值=%.1f | 预算=%d | top_k=%d",
        len(results), score_threshold, char_budget, top_k,
    )

    # ---- 闸门1：防御式排序 ----
    # 不信任输入顺序（虽然 rerank 返回的是有序列表）；
    # sorted 返回新列表，不原地修改输入
    ranked = sorted(                         # 用 sorted 生成新列表（不动调用方的数据）
        results,                             #   待排序的输入结果
        key=lambda result: result.score,     #   按每条结果的 score 字段排序
        reverse=True,                        #   降序：分数高的在前
    )

    # ---- 闸门2：质量关——低于阈值的一票否决 ----
    qualified = [                            # 列表推导式：筛选出合格的结果
        result                               #   保留通过过滤的结果
        for result in ranked                 #   遍历已排序的结果
        if result.score >= score_threshold   #   条件：分数达到及格线才保留
    ]

    if not qualified:                        # 如果全部低于及格线，一条都不剩
        return []                            # 返回空 → 上层走"没找到"兜底文案

    logger.info(
        "select | 质量关剔除 %d 条，剩 %d 条",
        len(ranked) - len(qualified), len(qualified),
    )

    # ---- 闸门3：贪心装填（按分数从高到低，能装就装，装不下就停） ----
    selected: list[SearchResult] = []        # 最终入选结果列表（累加器）
    used = 0                                 # 已装入的字符总数（预算计数器）

    for i, result in enumerate(qualified):   # 遍历合格结果，i 是下标（0 开始）
        cost = len(result.chunk.text)        # 这条片段的字符数 = 装填代价

        # 保底规则：第一条（过滤后分数最高的）无条件放入，
        # 即使超预算——0 条 context 的回答没有意义。
        # 之后的每条都要同时过 top_k 和预算两道检查
        if i > 0 and (                       # 第 0 条无条件装入；从第 1 条起才检查
            len(selected) >= top_k           #   检查1：数量已达 top_k 上限
            or used + cost > char_budget     #   检查2：装进去会超出字符预算
        ):
            break                            # 任一条件满足就停（已降序，后面分数更低，没必要再看）

        selected.append(result)              # 通过检查：这条入选
        used += cost                         # 累计已用字符数

    logger.info(
        "select | 入选 %d 条 | 用 %d/%d 字符",
        len(selected), used, char_budget,
    )
    # DEBUG: 谁进了、死因是什么——排障时最想要的一行
    logger.debug(
        "select | 入选明细: %s",
        [(r.chunk.id, round(r.score, 1), len(r.chunk.text)) for r in selected],
    )

    return selected                          # 返回最终入选列表（条数是动态的）


def build_context(results: list[SearchResult]) -> str:  # 把检索结果转成 LLM 可读的上下文文本
    """把检索结果转换为 LLM 可读的上下文文本。"""

    if not results:                          # 空输入
        return ""                            # 返回空字符串（上层会拼出无上下文的 prompt）

    parts: list[str] = []                    # 存放每条结果的文本片段

    for i, result in enumerate(results, start=1):  # 遍历结果，i 从 1 开始编号（Source 1, Source 2...）
        chunk = result.chunk                 # 取出该结果对应的文档块对象

        part = (                             # 拼接单条上下文文本块
            f"[Source {i}]\n"                # 来源编号：LLM 回答时可按此溯源
            f"doc_id: {chunk.doc_id}\n"      # 来源文档 ID
            f"chunk_id: {chunk.id}\n"        # 文档块 ID
            f"chunk_index: {chunk.index}\n"  # 块在文档内的位置序号
            f"score: {result.score:.4f}\n"   # 精排分数（保留 4 位小数，供模型判断可信度）
            f"content:\n{chunk.text}"        # 正文内容
        )

        parts.append(part)                   # 收集到列表

    return "\n\n".join(parts)                # 用空行分隔所有条目，拼成最终上下文
