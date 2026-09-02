from pathlib import Path

from minitypes import Document


SUPPORTED_EXTENSIONS = {".txt", ".md"}#支持的后缀


def load_document(path: str | Path, doc_id: str) -> Document:
    """读取一个文本文件并转换为 Document。"""
    #loader的职责应该是“加载文档”，而不是“管理文档编号”。
    file_path = Path(path)

    # 1. 文件是否存在
    if not file_path.exists():
        raise FileNotFoundError(f"文件不存在: {file_path}")
#在读取文件前先通过 is_file() 验证路径类型，可以尽早区分“输入路径不合法”和“文件读取/内容解析失败”，让职责和异常信息更清晰。
    # 2. 必须是文件，不能是目录
    if not file_path.is_file():
        raise IsADirectoryError(f"不是文件: {file_path}")

    # 3. 第一版只支持 txt / md
    if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"暂不支持该文件类型: {file_path.suffix}"
        )

    # 4. 读取文本
    text = file_path.read_text(encoding="utf-8")

    # 5. 空文档不进入后面的 RAG 流程
    if not text.strip():
        raise ValueError(f"文件内容为空: {file_path}")
#if not text
#= 文件完全没有任何字符

#if not text.strip()
#= 文件没有任何有效文本内容


#使用 strip() 仅用于判断文档是否只有空白字符，但保存时保留原始 text，避免无意改变原文格式或结构信息。
    # 6. 构造统一的 Document
    return Document(
        id=doc_id,
        text=text,
        source=file_path.as_posix(),
    )


#loader 只负责把“外部文件”转换成统一的 Document 对象；至于这个 Document 的身份标识 doc_id 怎么生成，应该由更上层的调用者、数据库或文档管理模块负责。
