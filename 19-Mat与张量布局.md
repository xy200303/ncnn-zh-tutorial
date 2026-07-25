# 19. Mat：张量布局、引用计数与 packing

`Mat` 是 ncnn 最重要的数据结构。它既是输入输出容器，也是每层传递特征图的方式。要读懂算子、内存与性能，必须先正确理解它；把它当作“普通连续 float 数组”会造成大量误判。

## 一个 Mat 里有哪些信息

在 `src/mat.h` 中，CPU `Mat` 记录：

| 字段 | 含义 |
| --- | --- |
| `data` | 实际数据地址 |
| `refcount` | 共享数据的引用计数 |
| `dims` | 逻辑维数，常见 1/2/3/4 |
| `w/h/d/c/n` | 宽、高、深度、通道、批次等逻辑尺寸 |
| `elemsize` | 一个**打包元素**占多少字节 |
| `elempack` | 一个打包元素含几个标量 |
| `cstep/nstep` | 相邻通道/批次的步长 |
| `allocator` | 负责释放该内存的 allocator |

对常见图像张量，构造调用 `Mat(w, h, c)`，逻辑访问更接近 CHW：先选通道，再选行和列。`w=224,h=224,c=3` 不代表数据是 HWC 排列。

## 为什么有 `cstep`

为了满足 SIMD 对齐，ncnn 在创建 Mat 时会对通道数据做对齐；`cstep` 可能大于 `w*h*d`。所以这段看似合理的代码并不总是安全：

```cpp
const float* all = (const float*)mat.data;
// 假设第 q 个通道从 all + q * w * h 开始  ← 不总成立
```

正确方式是让 Mat 计算步长：

```cpp
const float* channel_q = mat.channel(q);
```

`src/mat.cpp` 的 `create()` 和 `reshape()` 都显式计算 `cstep`；`clone()` 在步长不同的情况下会逐通道复制。由此可见，reshape 不一定是零拷贝：若新形状不能保持对齐和布局约束，它必须创建并搬运数据。

## 浅拷贝、clone 与生命周期

```cpp
ncnn::Mat a = ...;
ncnn::Mat b = a;         // 共享同一数据，引用计数增加
ncnn::Mat c = a.clone(); // 分配新内存并复制
```

这种引用计数让 Layer 传递 Blob 很便宜，也是图分支可以共享输入的基础。代价是：若原地修改共享 Mat，会改到其他使用者。因此运行时不会只因 Layer 声明 `support_inplace` 就盲目覆盖；还要看数据是否独占、是否还有消费者。

外部内存构造的 Mat 更需谨慎：Mat 是否拥有内存、外部缓冲何时失效、线程是否继续使用，都由构造方式与 allocator 决定。不要把临时 `std::vector` 的 `data()` 包成 Mat 后让 vector 立即析构。

## packing：让张量贴合 SIMD

`elempack` 表示一个逻辑元素装进多少个相同标量。例如 40 个 FP32 数：

```text
pack1: w = 40, elemsize = 4,  elempack = 1
pack4: w = 10, elemsize = 16, elempack = 4
```

pack4 并没有减少真实标量数；它改变了观察方式和内存排列，使一个 NEON/SSE 向量加载刚好得到 4 个 float。3D Mat 通常沿 `c` 轴 packing，2D Mat 通常沿 `h`，1D Mat 沿 `w`。当维度不能整除时，可能需要补零或退回 pack1。

`ncnn::convert_packing` 是显式转换工具。它有成本，因此性能设计要让相邻 Layer 尽可能在相同 packing 下连续运行；不断 `pack1 → pack4 → pack1` 可能比朴素计算还慢。

## CPU 与 GPU Mat

`VkMat` 与 `VkImageMat` 复用大部分 shape/packing 概念，但数据由 `VkAllocator` 管理，不能直接用 CPU 指针读取。需要通过 Vulkan command 上传/下载或统一内存映射接口。它们是“同一种逻辑张量在不同存储位置的表示”，而不是可以随意强制转换的 C++ 类型。

## 阅读练习

打开 `src/mat.cpp` 的 `Mat::create(w,h,c,elemsize,elempack,allocator)`，计算一个 `w=2,h=3,c=4,pack4` 的 shape；再对照 `docs/developer-guide/element-packing.md` 的内存示意。理解这一点后再读 SIMD 卷积会轻松很多。

## 一个 shape 例子

假设模型输出 80 个类别分数，FP32、pack1 时可视为 `w=80, elemsize=4, elempack=1`。若某个优化路径使用 pack4，同样 80 个标量可能表示为 `w=20, elemsize=16, elempack=4`。因此仅看到 `w=20` 不能断言输出只有 20 个数；真实标量数还要乘 `elempack`。

这也是读取输出时常见的错误来源。业务后处理通常希望普通 pack1 数组，可先确认/转换布局再解析；而框架内部应尽量保持 packed 状态，让相邻算子利用向量化，不要无意义地来回拆包。

## 空 Mat 与错误处理

`dims == 0` 常被 ncnn 用作“尚无数据”或“分配/计算失败后的空对象”信号。Layer 分配输出后应检查 `empty()`，并返回非 0 错码；调用者也应在 `extract` 失败时停止读取输出。把空 Mat 当成 shape 为零的正常结果继续解引用，会变成难定位的崩溃。
