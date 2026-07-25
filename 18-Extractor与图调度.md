# 18. Extractor：按需执行网络

很多初学者把 `Extractor` 当成 `Net::run()` 的别名。源码中的设计更精细：**Net 是已加载、基本只读的程序；Extractor 是这次运行的工作区和执行器。**

## Extractor 私有状态

`src/net.cpp` 中的 `ExtractorPrivate` 至少保存：

```text
const Net* net                 指向共享模型
vector<Mat> blob_mats          本次 CPU Blob 槽位
Option opt                     从 Net 拷贝的本次运行选项
vector<VkMat> blob_mats_gpu    本次 GPU Blob 槽位（启用 Vulkan 时）
```

`Net::create_extractor()` 会按 Blob 总数创建这些槽位。槽位起初 `dims == 0`，表示“本次尚未有值”。`input()` 只是把输入 Mat 放进指定槽位；它不会立即跑完整个网络。

## `extract()` 的按需计算

当调用 `ex.extract("out", feat)`：

1. 名字被转换为目标 Blob 索引。
2. 若该槽位已有值，直接取出缓存。
3. 若没有，查 `blobs()[index].producer` 得到生产它的 Layer。
4. 调用 `NetPrivate::forward_layer(layer_index, ...)`。
5. `forward_layer` 先检查每个 bottom；缺失时先递归计算它的 producer。
6. 所有输入就绪后，调用 `do_forward_layer` 真正执行该 Layer。

因此它不是单纯“按 param 从第一层循环到最后一层”，而是**以所取输出为根的依赖求值**。这允许取中间特征，也避免计算与当前输出无关的分支。

```text
extract(out2)
  → forward(add)
      → forward(relu) → forward(conv) → input
      → forward(skip) （conv 已缓存，不会重复计算）
```

## `do_forward_layer`：接口适配器

Layer 有四种 CPU forward 形态：单输入/多输入，原地/非原地。`do_forward_layer` 的工作是根据 Layer 的能力标志选择正确调用：

| Layer 属性 | 常见调用 |
| --- | --- |
| 单输入、非原地 | `forward(const Mat&, Mat&, opt)` |
| 单输入、可原地 | 优先 `forward_inplace(Mat&, opt)` |
| 多输入、多输出 | vector 版本的 `forward` |
| 多输入、可原地 | vector 版本的 `forward_inplace` |

当一个“理论上可原地”的输入被应用外部持有或数据引用并不独占时，不能破坏原值。lightmode 下源码会检查引用计数并在必要时 clone；对图分支，执行器更倾向于释放输入槽，未来需要时从 producer 重算。这个细节是 Graph 框架中“原地优化安全性”的核心。

## batch 的处理方式

ncnn 的传统接口更偏单样本。源码会针对具有 `n` 的 Mat 做批处理适配：把批次拆开计算或走 Layer 支持的路径，再合并输出。不要假设每个 Layer、每种 packing、每个 Vulkan 路径对任意 batch 都有相同收益；需要用目标模型测试。

## 为什么每帧新建 Extractor

同一个 Extractor 会缓存 `blob_mats`。若你只替换输入却复用旧执行状态，某些中间 Blob 仍被视作“已计算”，结果自然可能来自上一帧。新建 Extractor 的成本通常远低于一次网络推理，换来的却是清晰的请求隔离。

并发时可安全的基本模式是“共享加载好的 Net，线程/任务各自创建 Extractor”。若再共享自定义 allocator 或 GPU 资源，需确认其线程安全和生命周期。

## 用一个分支图走一遍

设 `conv` 同时给 `relu` 和 `skip` 使用，而最终需要 `add`：调用 `extract(add)` 时，执行器先发现 add 缺输入，于是分别计算 relu 与 skip；relu 缺输入时又计算 conv。等轮到 skip，若 conv 的结果仍在槽位中就直接使用；若 lightmode 已释放，执行器会按 producer 链重新计算 conv。

这就是“按需执行”的直观含义：Extractor 不是维护一份永久完整的网络快照，而是在当前请求中按目标把必要数据准备出来。它用内存、重复计算和缓存之间的选择，换取适合移动设备的可控行为。

## 为什么 `extract` 可以多次调用

同一个 Extractor 对同一输入可提取多个输出或中间 Blob。没有 lightmode 或数据尚在时，已有结果可直接复用；开启 lightmode 后，某些路径可能重算。调试时为了让现象稳定，可先关闭 lightmode、只用 CPU FP32，并固定提取顺序；确认正确后再恢复优化选项。
