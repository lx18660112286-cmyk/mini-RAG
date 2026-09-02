from openai import OpenAI

from config import API_BASE_URL, API_KEY, LLM_MODEL, REQUEST_TIMEOUT  # 新增引入 REQUEST_TIMEOUT


client = OpenAI(
    api_key=API_KEY,            # 鉴权密钥（环境变量注入，不硬编码）
    base_url=API_BASE_URL,      # 服务地址（DeepSeek 或其他 OpenAI 兼容端点）
    timeout=REQUEST_TIMEOUT,    # Timeout 层：单次请求 30s 封顶，到点抛 APITimeoutError（属于可重试白名单）
    max_retries=0,              # 关闭 SDK 内置重试！否则 SDK 层 3 次 × 我们的 3 次 = 9 次调用（重试放大）
)


def generate_answer(prompt: str) -> str:
    """调用 LLM，根据 prompt 生成回答。"""

    if not prompt.strip():
        raise ValueError("prompt must not be empty")

    if not API_KEY:
        raise ValueError("OPENAI_API_KEY is not set")

    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
        temperature=0.2,
    )

    answer = response.choices[0].message.content

    if answer is None:
        return ""

    return answer.strip()
