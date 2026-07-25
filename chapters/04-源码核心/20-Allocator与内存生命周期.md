# 20. Allocator：内存复用与 lightmode

推理速度不只取决于乘加次数。移动端每帧反复申请、释放大块激活内存会引入锁竞争、碎片和不稳定延迟。ncnn 用 allocator 和执行期生命周期管理来解决这个问题。

## 三类内存，三种用途

从 `Option` 可看到常见的 allocator 槽位：

| allocator | 存什么 | 生命周期特点 |
| --- | --- | --- |
| `blob_allocator` | Layer 输出、会成为图中 Blob 的数据 | 可能被后继 Layer 使用较久 |
| `workspace_allocator` | 算法临时缓冲，如 im2col | 通常只在一个 Layer 内短暂存在 |
| Vulkan blob/workspace/staging | GPU buffer、临时资源、传输缓冲 | 还受 GPU 命令完成时间约束 |

将 workspace 和 blob 混用会降低复用效果，也使峰值难以解释。

## PoolAllocator 的工作方式

`src/allocator.cpp` 中 `PoolAllocator` 维护两张链表：

```text
budgets：空闲、可复用的内存块
payouts：正在被 Mat 使用的内存块
```

`fastMalloc(size)` 先在 budgets 寻找“足够大且不浪费太多”的块；找到后移到 payouts。`fastFree(ptr)` 不立刻归还操作系统，而是从 payouts 移回 budgets。`size_compare_ratio` 控制可接受的尺寸差，`size_drop_threshold` 防止缓存块无限增长。

`PoolAllocator` 对 budgets 和 payouts 加锁，适合需要内部线程安全的复用情形；`UnlockedPoolAllocator` 去掉锁，开销更小，但调用者必须确保不会并发访问同一 allocator。两者都不应在仍有 Mat 指向其内存时析构；源码会把这种情况当成严重错误报告。

## lightmode 到底释放什么

`Extractor::set_light_mode(true)` 只改变本次 Extractor 的 `Option`。在 `NetPrivate::do_forward_layer` 里，Layer 完成后会对本次用作 bottom 的 Blob 槽调用 `release()`，让引用计数下降并归还 allocator。它不是预先做“最后消费者”静态分析，而是依赖按需递归执行：将来确实又需要这个 Blob 时，再由其 producer 重新计算。

用图理解它：

```text
A → B → C
```

执行 B 后，A 的输出槽可释放；执行 C 后，B 的输出槽也可释放。若有分支后续再次请求 A，运行时会重走 A 的 producer 链。lightmode 不会释放你已经赋给应用变量的输出，因为该 Mat 的引用计数仍然存在。

## 内存峰值为何会高

峰值大致由以下部分相加：

```text
权重常驻
+ 同时存活的激活 Blob
+ 当前 Layer 的 workspace
+ 输入/输出和应用侧缓存
+ 并发 Extractor 数
+ GPU 传输与命令尚未完成的资源
```

权重文件只有几十 MB，不代表运行峰值也只有几十 MB。例如高分辨率分割网络同时保留多尺度 skip connection 时，激活可能更大。首要优化通常是减少输入尺寸、控制并发、启用 lightmode，再考虑池策略。

## 实战规则

1. 先用默认 allocator 获得正确性和峰值基线。
2. 稳态视频/批量任务再考虑池复用。
3. 自定义池的生命周期必须覆盖所有使用它的 Mat/Extractor。
4. 发生偶发崩溃时，先撤掉自定义 allocator，排除所有权错误。
5. GPU allocator 只有在命令提交完成、资源确实不用后才能 reclaim。

官方自定义 allocator 文档在 `docs/developer-guide/custom-allocator.md`；它应在理解本章后再阅读。

## 为什么“复用”不等于“内存泄漏”

使用 PoolAllocator 时，一次推理结束后释放的块可能仍显示为进程占用，因为它被放回 `budgets` 等待下一帧复用，而非马上还给操作系统。这是性能策略，不必然是泄漏。真正可疑的是：重复执行相同输入后，正在使用的 payouts 或总峰值持续增长，且不会在任务结束后稳定。

区分两者的方法是持续跑固定工作负载，观察预热后是否趋于平台期；同时检查是否把每帧输出、Extractor 或外部 Mat 存进了永不清理的容器。先理解所有权，再调整池阈值。

## workspace 为什么可以更激进

workspace 只服务当前 Layer 的内部算法，例如把局部窗口展开成临时矩阵。Layer 返回后它不应再被任何图边读取，所以可以快速归还池。Blob 则是图中“真正传给下一层的结果”，可能活得更久。这两个概念分开，正是 ncnn 能在不牺牲语义的前提下复用内存的原因。
