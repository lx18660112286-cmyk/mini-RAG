"""Golden 测试集：人工标注的固定考卷。

标注的是"答案要点关键词"而不是 chunk_id——
重新索引（改 CHUNK_SIZE 等）后考卷依然有效，不会因为 id 漂移而作废。
"""
GOLDEN = [
    {
        "question": "Redis 有哪些持久化方式？",          # 题目
        "expected_keywords": ["RDB", "AOF"],            # 答案必须覆盖的要点
    },
    {
        "question": "RDB 是什么类型的持久化？",
        "expected_keywords": ["快照"],
    },
    {
        "question": "AOF 持久化的特点是什么？",
        "expected_keywords": ["追加日志", "写操作"],
    },
    {
        "question": "RDB 和 AOF 有什么区别？",
        "expected_keywords": ["快照", "追加日志"],
    },
    {
        "question": "Redis 支持哪些数据结构？",
        "expected_keywords": ["string", "hash", "list"],
    },
    {
        "question": "Redis 的有序集合是什么？",
        "expected_keywords": ["sorted set"],
    },
    {
        "question": "Redis 常用来做什么？",
        "expected_keywords": ["缓存"],
    },
    {
        "question": "为什么 Redis 能减少数据库压力？",
        "expected_keywords": ["缓存", "热点数据"],
    },
    {
        "question": "Redis 的数据存在哪里？",
        "expected_keywords": ["内存"],
    },
    {
        "question": "Redis 是什么？",
        "expected_keywords": ["内存", "数据存储"],
    },
]
