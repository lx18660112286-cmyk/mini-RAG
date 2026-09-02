import os

CHUNK_SIZE = 100
OVERLAP = 40
TOP_K = 3
CANDIDATE_K = 10        # 粗排召回的候选池大小
SCORE_THRESHOLD = 6.0   # 精排分低于此值的候选直接出局（对应 0~10 分制）
CONTEXT_CHAR_BUDGET = 1500  # 进 context 的字符预算（len(chunk.text) 累计）

# ---- 外部依赖防护三参数：Timeout / Retry / Fallback 的"预算" ----
REQUEST_TIMEOUT = 30.0  # Timeout：单次 API 调用最多等 30 秒，超时抛 APITimeoutError，不无限挂死
MAX_RETRIES = 2         # Retry：失败后最多重试 2 次（总尝试 = 1 + 2 = 3 次）
RETRY_BASE_DELAY = 1.0  # 退避基准延迟（秒）：实际等待 = 基准 × 2^尝试次数 + 抖动 → 1s、2s、4s

LOG_LEVEL = os.getenv(
    "MINIRAG_LOG_LEVEL",
    "WARNING",  # 默认安静：WARNING 以下全部吞掉，CLI 输出干净
).upper()

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "text-embedding-3-small",
)

LLM_MODEL = os.getenv(
    "LLM_MODEL",
    "deepseek-v4-flash",
)

API_BASE_URL = os.getenv(
    "OPENAI_BASE_URL",
    "https://api.deepseek.com",
)

API_KEY = os.getenv("OPENAI_API_KEY")
