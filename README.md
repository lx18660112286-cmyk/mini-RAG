# mini-RAG
从零实现一个最小化 RAG，用来真正理解 RAG 原理。

当前项目是学习项目，不追求功能完整和工程复杂度。

给Agent约束：

不使用 LangChain、LightRAG、LlamaIndex、Dify 等 RAG 框架。

第一版不使用向量数据库，向量直接保存在 Python 内存中。

第一版只处理 TXT/Markdown，不处理 PDF。

暂时不使用 FastAPI，先使用命令行完成完整 RAG 流程。

不要一次性生成完整项目。

核心代码由我自己写，你主要担任老师和 Code Reviewer。

除非我明确说“给我实现”，否则不要直接给出完整函数实现。

遇到一个功能时，先解释“输入 → 处理 → 输出”，然后给我函数签名和 TODO，让我自己实现。

我完成代码后，你帮我 Review，并通过提问检查我是否真正理解。

最终我要自己实现：

document → chunk → embedding → cosine similarity → TopK retrieval → context → prompt → LLM response
