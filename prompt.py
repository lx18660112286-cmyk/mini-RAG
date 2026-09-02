def build_prompt(question: str, context: str) -> str:
    """根据用户问题和检索上下文构造最终 Prompt。"""

    if not question.strip():
        raise ValueError("question must not be empty")

    if not context.strip():
        return (
            "你是一个知识库问答助手。\n"
            "当前没有检索到任何相关资料。\n"
            "请不要编造答案，只能回答：没有在知识库中找到相关信息。\n\n"
            f"用户问题：\n{question}"
        )

    return (
        "你是一个严谨的知识库问答助手。\n"
        "请只根据【参考资料】回答【用户问题】。\n"
        "如果参考资料中没有答案，请明确说明：没有在知识库中找到相关信息。\n"
        "不要编造参考资料之外的内容。\n"
        "回答时尽量简洁、准确，并在必要时引用 Source 编号。\n\n"
        "【参考资料】\n"
        f"{context}\n\n"
        "【用户问题】\n"
        f"{question}\n\n"
        "【回答】"
    )
