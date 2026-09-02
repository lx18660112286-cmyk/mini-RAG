"""外部依赖统一防护层：Retry（含指数退避+抖动）+ Fallback。

Timeout 不在这层管——它属于 client 的职责，在 llm.py 创建 OpenAI
实例时用 timeout=REQUEST_TIMEOUT 配置。分层原则：一层只管一件事。
"""
import random                                  # 抖动用：给等待时间加随机偏移
import time                                    # 退避等待用：time.sleep

import openai                                  # 引 SDK 的异常类型做错误分类

from config import MAX_RETRIES, RETRY_BASE_DELAY  # 重试预算从配置读，不写死
from logger import get_logger                  # 统一日志工厂

logger = get_logger("resilience")              # 本模块专属 logger

# ---- 可重试错误白名单：判断标准是"再试一次，结果可能不同" ----
RETRYABLE_ERRORS = (
    openai.APITimeoutError,      # 超时：可能是瞬时拥塞，等等再试有意义
    openai.APIConnectionError,   # 连接失败：网络抖动，重试有意义
    openai.RateLimitError,       # 429 限流：等配额恢复后重试有意义
    openai.InternalServerError,  # 5xx 服务端错误：偶发故障，重试有意义
)
# 注意 401（认证错）、400（参数错）不在名单里——它们不在 except 元组中，
# 异常会天然穿透本函数直接抛给调用方，这就是"不可重试不重试"的实现方式

RAISE = object()  # 哨兵对象：区分"调用方没传 fallback"和"传了 None"两种情况


def with_retry(
    fn,                                        # 无参 callable：用 lambda 把真实调用的参数包进去
    *,
    what: str,                                 # 动作名（如 "rerank打分 chunk=7"），只进日志，方便排障定位
    retries: int = MAX_RETRIES,                # 重试次数上限（不含第一次）
    base_delay: float = RETRY_BASE_DELAY,       # 指数退避的基准秒数
    fallback=RAISE,                            # 重试耗尽后的兜底返回值；不传（保持哨兵）则抛最后一个异常
):
    """调用 fn，失败按白名单重试 + 指数退避，耗尽后走 fallback 或抛异常。"""

    for attempt in range(retries + 1):         # 总尝试 = 1 次首发 + retries 次重试
        try:                                   # 尝试执行真实调用
            return fn()                        # 成功：结果直接返回，循环结束
        except RETRYABLE_ERRORS as e:          # 只捕白名单内的可重试异常
            if attempt < retries:              # 还有重试名额
                # 指数退避：第 1 次重试等 base×1，第 2 次等 base×2……
                delay = base_delay * 2 ** attempt
                # 抖动：叠加一段随机偏移，防止大量客户端被同时限流后
                # 在同一秒集体重试（惊群效应），把重试请求在时间上打散
                delay += random.uniform(0, base_delay * 0.5)
                logger.warning(                # WARNING：每次重试都是一次可观测的异常事件
                    "resilience | %s 第 %d/%d 次失败（%s），%.1fs 后重试",
                    what,                      # 哪个动作失败了
                    attempt + 1,               # 当前是第几次失败
                    retries + 1,               # 总共允许几次失败
                    e.__class__.__name__,      # 异常类名（RateLimitError 等），不打全堆栈防刷屏
                    delay,                     # 本次等多久——从日志时间戳就能验证退避在生效
                )
                time.sleep(delay)              # 同步等待后进入下一轮 for 循环 = 重试
            else:                              # 重试名额已用完（attempt == retries）
                logger.error(                  # ERROR：彻底失败，这是排障的关键一行
                    "resilience | %s 重试 %d 次全部耗尽：%s",
                    what,
                    retries,
                    e,                         # 最后一次的异常内容
                )
                if fallback is not RAISE:      # 调用方提供了兜底值（包括故意传 None/空串）
                    return fallback            # 降级：返回 fallback，调用方无感知继续跑
                raise                          # 没提供兜底 → 裸 raise 原样抛出最后的异常（快速失败）
