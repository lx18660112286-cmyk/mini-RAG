import sys

from rag import MiniRAG


def main() -> None:
    if len(sys.argv) < 2:                              # ① 判断有没有传参数
        print("Usage: python cli.py <document_path>")  # ② 没传就打印用法
        return                                         # ③ 直接结束程序

    document_path = sys.argv[1]

    rag = MiniRAG()

    print(f"Indexing document: {document_path}")
    chunks = rag.index_document(document_path)

    print(f"Indexed {len(chunks)} chunks.")

    while True:
        question = input("\nQuestion: ").strip()

        if question.lower() in {"exit", "quit", "q"}:
            print("Bye.")
            break

        if not question:
            continue

        print("\n--- Retrieved Chunks ---")
        results = rag.retrieve(question)

        if not results:
            print("No relevant chunks found.")
            continue

        for i, result in enumerate(results, start=1):
            chunk = result.chunk

            print(f"\n[{i}] score={result.score:.4f}")
            print(f"doc_id={chunk.doc_id}, chunk_id={chunk.id}, index={chunk.index}")
            print(chunk.text[:300])

        print("\n--- Answer ---")
        answer = rag.ask(question)
        print(answer)


if __name__ == "__main__":
    main()
