# Redis

Redis 是一个基于内存的数据存储系统。

## 持久化

Redis 支持 RDB 和 AOF 两种主要持久化方式。

RDB 是快照持久化方式，会在指定时间间隔生成数据快照。

AOF 是追加日志持久化方式，会记录每次写操作。

## 数据结构

Redis 支持 String、Hash、List、Set、Sorted Set 等数据结构。

## 缓存

Redis 常用于缓存热点数据，以减少数据库压力。
