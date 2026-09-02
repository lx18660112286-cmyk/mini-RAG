"""日志工厂：统一 logger 的命名、格式和级别。

级别由环境变量 MINIRAG_LOG_LEVEL 控制：
- WARNING（默认）：安静，只报解析失败等问题
- INFO：每个环节一行"判决书"，日常排障首选
- DEBUG：完整现场，含 prompt 全文和逐条分数
"""
import logging

from config import LOG_LEVEL

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def get_logger(name: str) -> logging.Logger:
    """获取模块级 logger，统一命名 minirag.<模块名>。"""

    logger = logging.getLogger(f"minirag.{name}")

    # 防止重复初始化（模块可能被多次 import 触发到这里）
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_FORMAT))
        logger.addHandler(handler)
        logger.setLevel(LOG_LEVEL)
        logger.propagate = False

    return logger
