# 21. Layer 与卷积优化：从语义到 SIMD

Layer 是 ncnn 对“一个算子”的抽象。理解 Layer 的能力标志和卷积实现，是理解框架如何在保持语义的前提下追求性能的关键。

## Layer 基类表达什么

`src/layer.h` 既定义生命周期，也声明能力：

```text
load_param / load_model         读取本层配置和权重
create_pipeline / destroy_pipeline  准备或释放后端资源
forward / forward_inplace       执行 CPU 算子
upload_model                    上传 GPU 权重
forward(VkMat, ...)             执行 GPU 算子

one_blob_only                   是否单输入单输出
support_inplace                 是否可以原地改写
support_packing                 是否懂 elempack
support_vulkan                  是否有 Vulkan 实现
```

这些 flag 不是装饰。`NetPrivate::do_forward_layer` 据此选择调用接口、决定是否需要拷贝，以及 GPU 调度是否可行。错误地标记 `support_inplace` 或 `support_packing` 往往导致“只在某些 shape/分支下错误”的难排查 bug。

## 从普通卷积看 Layer 生命周期

通用实现位于 `src/layer/convolution.cpp`。构造函数设置“单输入但不原地”；`load_param` 读取输出通道、kernel、stride、padding、bias、激活和 INT8 标志；`load_model` 读取权重、bias 和量化 scale。

`forward` 的逻辑可概括为：

```text
检查 INT8 / 特殊兼容路径
对输入做 padding
根据 (input, kernel, stride, dilation) 算输出 shape
分配 output Mat
遍历 output channel、输出坐标、输入 channel、kernel 坐标
累加 input × weight + bias
应用融合 activation
```

朴素实现可读性很好，也是所有优化版本必须对齐的语义基线。它会预计算 kernel 的空间 offset，并按输出通道 OpenMP 并行；这比最直白的五层索引循环更接近真实内存访问。

## 为什么卷积会有许多算法

普通卷积的直接计算量约为：

```text
输出宽 × 输出高 × 输入通道 × 输出通道 × kernel宽 × kernel高
```

不同 shape 适合不同实现：

| 路线 | 思想 | 典型代价 |
| --- | --- | --- |
| direct | 直接滑动卷积核 | 简洁，但 SIMD/缓存利用有限 |
| im2col + SGEMM | 展开局部窗口后矩阵乘 | 有展开临时内存和搬运 |
| Winograd | 变换域减少小核乘法 | 变换成本、数值误差、shape 限制 |
| 1×1 GEMM | 1×1 卷积本质矩阵乘 | 受 layout 和通道规模影响 |
| depthwise | 每通道独立计算 | 算力少但更容易受带宽限制 |

`Option` 中的 `use_winograd_convolution`、`use_sgemm_convolution` 只是允许选择，具体 Layer 仍会依据输入 shape、packing 和 CPU 能力作判断。不能因为某算法理论乘法少，就假设端到端一定更快。

## 平台专用实现如何接管

ARM/x86/RISC-V 目录的 `Convolution_*` 通常继承或包装通用语义，重写 pipeline/forward，完成权重重排、pack4/pack8/pack16，以及 NEON/AVX/RVV 内核调用。核心技巧有：

- **权重预重排**：让连续加载恰好适合向量寄存器。
- **输出分块**：在 L1/L2 cache 可容纳的范围内计算，减少重复读。
- **向量化**：一次计算多个通道或多个像素。
- **融合**：把 bias、激活等放进同一个内核，减少中间写回。

优化内核并非“更快的 for 循环”而已；它通常要求输入、输出、权重都采用特定 packing。因此 fallback 路径和 packing 转换同样重要。

## 如何读一个优化 Layer

推荐顺序：通用 `convolution.cpp` → 某架构的 `convolution_<arch>.cpp` → 名称含 `pack` 的内核 → 对应 `test_convolution.cpp`。每读一段都问：输入 shape/packing 是什么？权重如何排列？哪个循环被并行/向量化？输出如何与通用版比对？

## 用一个小卷积理解计算量

输入为 224×224、32 通道，输出为 224×224、64 通道，使用 3×3 卷积。每个输出位置、每个输出通道都要看 `3×3×32=288` 个输入与权重对；总乘加量约为 `224×224×64×288`，已经是近十亿级操作。卷积是视觉模型热点并不神秘。

优化的目标不是改变数学式，而是让这些乘加更少等待数据：一次读到多通道（packing/SIMD）、把常用数据留在 cache（分块）、把 bias/激活和卷积一起做（融合）、针对小核减少乘法（Winograd）。每种方式都会改变内存访问或数值路径，因此都需要回归测试。

## 激活融合是什么

许多卷积后立刻接 ReLU、Sigmoid 等激活。若先写完整卷积输出到内存，再读回来执行 ReLU，会多一次写和读；若在卷积计算出一个元素的瞬间调用激活函数，则无需中间特征图。这就是融合。它通常提高速度、降低内存，但会让中间层调试和图转换更需要明确语义。
