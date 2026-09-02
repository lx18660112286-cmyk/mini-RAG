"""resilience 自测：不依赖真实 API，全部用假异常模拟故障。

跑法：python test_resilience.py
覆盖三条路径：重试后成功 / 耗尽走 fallback / 不可重试异常穿透。
"""
import openai                                  # 构造白名单内的假异常
from types import SimpleNamespace              # 用轻量假对象代替 httpx.Response

from resilience import with_retry             # 被测对象

# 假请求/假响应：SDK 异常构造时只读取 response 的 request、status_code、headers
# 三个属性，所以 SimpleNamespace 就够用——顺带验证了"异常对象只需满足最小接口"
REQUEST = SimpleNamespace(method="POST", url="https://api.test/v1/chat/completions")
RESPONSE = SimpleNamespace(request=REQUEST, status_code=429, headers={})


def _rate_limit() -> openai.RateLimitError:
    """造一个带假响应的 429 异常（SDK 异常构造时必须传 response）。"""
    return openai.RateLimitError("模拟 429 限流", response=RESPONSE, body=None)


def test_retry_then_success() -> None:
    """场景 1：前 2 次失败、第 3 次成功 → 应重试 2 次后拿到结果。"""

    calls = {"n": 0}                          # 调用计数器

    def flaky() -> str:
        calls["n"] += 1                       # 每被调一次 +1
        if calls["n"] < 3:                    # 前两次
            raise _rate_limit()               # 抛可重试异常
        return "ok"                           # 第三次成功

    result = with_retry(flaky, what="自测-重试", base_delay=0.01)  # base_delay 调小，测试不真等几秒
    assert result == "ok"                     # 应拿到成功结果
    assert calls["n"] == 3                    # 应恰好调用 3 次（1 首发 + 2 重试）
    print(f"1) 重试后成功：{calls['n']} 次调用 → {result}")


def test_fallback() -> None:
    """场景 2：永远失败 → 重试耗尽后返回 fallback，不抛异常。"""

    calls = {"n": 0}                          # 调用计数器

    def always_fail() -> str:
        calls["n"] += 1                       # 每被调一次 +1
        raise _rate_limit()                   # 次次都失败

    result = with_retry(
        always_fail,
        what="自测-fallback",
        fallback="降级值",                     # 提供了兜底 → 耗尽后应返回它
        base_delay=0.01,
    )
    assert result == "降级值"                  # 应拿到兜底值而非异常
    assert calls["n"] == 3                    # 总尝试次数 = 1 + MAX_RETRIES(默认 2)
    print(f"2) 耗尽走 fallback：{calls['n']} 次调用 → {result}")


def test_non_retryable() -> None:
    """场景 3：ValueError 不在白名单 → 一次都不重试，直接穿透抛出。"""

    calls = {"n": 0}                          # 调用计数器

    def bad() -> str:
        calls["n"] += 1                       # 每被调一次 +1
        raise ValueError("不可重试")            # 非白名单异常

    try:
        with_retry(bad, what="自测-穿透", base_delay=0.01)
    except ValueError:                        # 预期：原样抛出
        assert calls["n"] == 1                # 关键断言：一次都没重试
        print(f"3) 不可重试异常穿透：{calls['n']} 次调用后直接抛出，未重试")
    else:
        raise AssertionError("ValueError 应该被抛出，而不是被吞掉")  # 吞掉即 bug


if __name__ == "__main__":
    test_retry_then_success()
    test_fallback()
    test_non_retryable()
    print("=== resilience 全部自测通过 ===")
