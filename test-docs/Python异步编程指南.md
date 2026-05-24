# Python 异步编程指南

## 什么是异步编程

异步编程是一种并发编程范式，允许程序在等待 I/O 操作时不被阻塞，从而高效利用 CPU 资源。Python 从 3.4 版本引入 `asyncio` 库，在 3.7 版本后语法趋于稳定。

## async/await 语法

```python
import asyncio

async def fetch_data(url: str) -> str:
    print(f"开始请求: {url}")
    await asyncio.sleep(1)  # 模拟网络请求
    return f"来自 {url} 的数据"

async def main():
    tasks = [fetch_data(f"https://api.example.com/{i}") for i in range(3)]
    results = await asyncio.gather(*tasks)
    print(results)

asyncio.run(main())
```

## 事件循环原理

事件循环（Event Loop）是异步编程的核心。它在单线程中维护一个任务队列，当协程遇到 `await` 时，将控制权交还给事件循环，转而执行其他任务。

## 常见误区

1. **异步不等于并行**：asyncio 是单线程的，适合 I/O 密集型任务，不适合 CPU 密集型任务
2. **阻塞代码破坏异步**：在协程中调用 `time.sleep()` 会阻塞整个事件循环，应使用 `await asyncio.sleep()`
3. **忘记 await**：只写 `fetch_data()` 不会执行，必须 `await fetch_data()` 才会运行

## 最佳实践

- 使用 `asyncio.gather()` 并发执行多个协程
- 使用 `asyncio.create_task()` 创建后台任务
- 使用 `asyncio.Semaphore` 限制并发数
- 数据库操作推荐使用 SQLAlchemy 的异步模式（`asyncpg` 驱动）
