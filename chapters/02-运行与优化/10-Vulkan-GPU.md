# 10. Vulkan GPU 推理：从“Vulkan 是什么”讲起

这一章先不看 ncnn API。先回答三个问题：**Vulkan 是什么？它为什么能做神经网络推理？什么时候值得把模型交给它？** 理解这些概念后，`net.opt.use_vulkan_compute = true` 才不只是一个神秘开关。

## Vulkan 是什么

Vulkan 是 Khronos 制定的一套**跨平台、低开销的图形与通用计算 API 标准**。它不是显卡、不是驱动、也不是 NVIDIA 专属技术；Intel、AMD、NVIDIA、Qualcomm、ARM 和 Apple 的设备可通过各自驱动提供 Vulkan 能力（Apple 通常经由 MoltenVK 映射到 Metal）。

可以把它理解为“应用向 GPU 下达工作指令的一门标准语言”：

```text
你的程序
  └─ Vulkan API：创建资源、录制命令、提交任务
       └─ 显卡厂商驱动：把标准命令翻译给具体 GPU
            └─ GPU：大量小核心并行执行
```

OpenGL 更偏传统图形渲染，许多状态由驱动隐式管理；Vulkan 则要求应用显式描述内存、资源状态、命令和同步。这让使用门槛更高，却能减少驱动猜测和运行时开销，也更适合需要稳定控制的计算任务。

## Vulkan 不只用来画图：什么是 compute shader

GPU 最初擅长把同一种图形计算应用到海量像素；神经网络的卷积、矩阵乘和逐元素激活同样有“对大量数据重复执行相同公式”的特征。因此 Vulkan 提供 **compute shader（计算着色器）**：它不是绘制三角形，而是一个运行在 GPU 上的大规模并行小程序。

例如 ReLU 的数学式是 `y = max(x, 0)`。CPU 可能用 4/8/16 路 SIMD 一次处理一小组数字；GPU 可以启动成千上万个 invocation，让每个 invocation 处理一个或一组元素。卷积则让不同 invocation 分担输出像素/输出通道的计算。

```text
CPU：for 每个元素 { y[i] = max(x[i], 0) }

GPU compute shader：
  invocation 0 处理 y[0]
  invocation 1 处理 y[1]
  invocation 2 处理 y[2]
  ... 大量 invocation 并行
```

并行不是免费午餐：GPU 需要把数据放到它可访问的内存中，启动命令也有固定成本。数据很少或只计算一次时，CPU 反而可能更快。

## 为什么 ncnn 选择 Vulkan，而不只支持 CUDA

CUDA 在 NVIDIA GPU 上很成熟，但只能用于 NVIDIA；Metal 主要属于 Apple 平台；OpenCL 在一些移动平台的运行时可用性和部署策略存在限制。ncnn 面向手机、嵌入式和桌面端，选择 Vulkan 的核心原因是**一套后端覆盖多个厂商和操作系统**。

这不意味着 Vulkan 必然胜过 CUDA/TensorRT。CUDA/TensorRT 在 NVIDIA 专用环境中常有更丰富的深度学习生态和更高优化上限；ncnn Vulkan 解决的是“在不绑定单一显卡厂商的前提下，尽量使用设备 GPU”这一部署问题。

## GPU 推理的最小心智模型

先用物流类比理解四个概念：

| Vulkan 概念 | 类比 | 在推理中做什么 |
| --- | --- | --- |
| GPU memory / buffer / image | 仓库 | 存输入、权重、特征图、输出 |
| compute shader | 流水线工序 | 实现卷积、ReLU、softmax 等算子 |
| command buffer / `VkCompute` | 发货单 | 记录“上传→执行层 A→执行层 B→下载” |
| queue 与同步 | 运输队和签收 | 将命令交给 GPU，并确保结果完成后才能读取 |

实际调用往往不是“执行一层就立刻等结果”：应用先把多个操作**录制**到命令对象，再一起提交。这样 GPU 可以连续工作，CPU 不必在每层等待。

```text
CPU 录制：upload(input)
CPU 录制：conv shader
CPU 录制：relu shader
CPU 录制：download(output)
CPU 提交：submit_and_wait()
GPU 执行：按依赖顺序完成上述工作
```

“录制”与“执行”分离，是 Vulkan 资源生命周期和同步问题的根源：录制后、GPU 实际执行完成前，不能释放它还在使用的 buffer。

## ncnn 如何把这些概念包装起来

ncnn 没把原始 Vulkan 细节直接暴露给普通推理代码，而是在 `src/` 中提供对应包装：

| ncnn 类型/位置 | 对应概念 | 初学者应记住什么 |
| --- | --- | --- |
| `VulkanDevice`，`src/gpu.h` | 一块 GPU 及其能力 | 选择设备、查询 FP16/INT8/队列等能力 |
| `VkMat` | GPU buffer 中的张量 | 适合线性张量数据 |
| `VkImageMat` | GPU image 中的张量 | 某些算子可利用 image 存储访问 |
| `VkTransfer`，`src/command.h` | 数据传输命令 | 负责 upload/download/copy |
| `VkCompute`，`src/command.h` | 计算命令记录器 | 负责记录 shader dispatch 并提交 |
| `Pipeline`，`src/pipeline.h` | 已准备好的计算流水线 | shader + 资源布局 + 专用参数 |
| `VkAllocator` | GPU 内存分配器 | 管理 blob/workspace/staging 内存 |

CPU 张量是 `Mat`，GPU 张量是 `VkMat`/`VkImageMat`。三者形状概念相似，但数据位置不同；不能把 CPU 指针当作 GPU buffer 使用。

## 设备能力：为什么同为 Vulkan，表现仍不同

支持 Vulkan 只说明“可以调用这套 API”，不表示所有硬件特性一样。`VulkanDevice` 会查询并暴露许多能力，例如：

- 计算队列数量与 workgroup 限制；
- FP16 storage、FP16 arithmetic、INT8 storage/arithmetic；
- subgroup（类似 GPU 内部向量协作）能力；
- buffer/image 存储格式；
- 驱动已知问题和黑名单。

因此 ncnn 会依据设备能力选择可用 shader 路径和精度。不能仅凭“手机有 Vulkan”就承诺 FP16 一定更快或 INT8 一定可用。实际信息可通过 ncnn 的 GPU 枚举日志、`get_gpu_count()`，以及系统工具（如桌面 Linux 的 `vulkaninfo`）确认。

## 什么时候应考虑 Vulkan

GPU 通常更可能获益于：较大的卷积/矩阵计算、高分辨率特征图、连续视频流、多个可连续执行的 GPU Layer，或输入本来就由 GPU 图像管线产生的场景。

CPU 往往更合适于：小型分类模型、单次偶发请求、算子频繁回退 CPU、预处理/后处理都在 CPU，或目标设备 Vulkan 驱动不稳定的场景。

端到端延迟可粗略理解为：

```text
GPU 总耗时 = 上传 + GPU 排队/启动 + 所有 GPU 算子 + 下载 + 必要同步
CPU 总耗时 = 所有 CPU 算子 + CPU 侧预处理/后处理
```

只有当 GPU 节省的计算时间大于额外传输和调度成本时，GPU 才会更快。故“GPU 利用率低”或“打开 Vulkan 更慢”并不一定是 bug。

## 在 ncnn 中启用：构建与运行是两步

第一步是**构建期**把 Vulkan 后端编进 ncnn：

```bash
cmake -S . -B build -DNCNN_VULKAN=ON
cmake --build build --config Release
```

第二步是**运行期**在加载模型前选择 Vulkan：

```cpp
#include "net.h"
#include "gpu.h"

if (ncnn::get_gpu_count() <= 0)
{
    // 记录原因或使用 CPU 路径
}

ncnn::Net net;
net.set_vulkan_device(0);          // 多 GPU 时可明确选择
net.opt.use_vulkan_compute = true; // 必须在 load_param/load_model 前设置

if (net.load_param("model.param") != 0) return -1;
if (net.load_model("model.bin") != 0) return -1;
```

如果构建时没有 `NCNN_VULKAN`，相关 API 不会具备可用后端；如果系统没有可用驱动，`get_gpu_count()` 可能为 0。应用应有明确的 CPU fallback，而不是只在用户设备上崩溃。

### 上面每一行分别是什么意思

| 代码 | 它是什么 | 为什么要有它 |
| --- | --- | --- |
| `#include "net.h"` | 引入 `Net`、`Extractor`、`Mat` 等推理 API 的声明 | 告诉 C++ 编译器这些类存在 |
| `#include "gpu.h"` | 引入 GPU 枚举和 Vulkan 相关声明 | 需要查询/选择 GPU 时使用 |
| `get_gpu_count()` | ncnn 扫描驱动后发现的可用 GPU 数 | 0 代表此时不应走 Vulkan |
| `ncnn::Net net` | 一个 C++ 对象，代表将要加载的模型 | 它还没有任何 Layer 或权重 |
| `net.opt` | Net 的运行选项集合（`Option`） | 设置精度、线程、Vulkan、内存策略等 |
| `use_vulkan_compute = true` | 一个布尔开关 | 请求 Layer 优先使用 Vulkan compute 实现 |
| `set_vulkan_device(0)` | 选择第 0 个 ncnn 枚举到的 GPU | 多 GPU 机器避免默认选错设备 |
| `load_param(...)` | 读取网络图和每层参数 | `.param` 描述 Layer 如何连接 |
| `load_model(...)` | 读取权重数字 | `.bin` 保存卷积核、bias 等训练结果 |

`use_vulkan_compute` 的名字很重要：它的含义是“用 Vulkan 的**计算**能力”，不是“显示一张图”，也不是“强制所有 Layer 都在 GPU”。没有 GPU 实现的 Layer 仍可能走 CPU fallback。

## 一次普通 GPU 推理发生了什么

应用仍可以用 `Extractor`：

```cpp
ncnn::Extractor ex = net.create_extractor();
ex.input("in0", input_cpu);
ncnn::Mat output_cpu;
int ret = ex.extract("out0", output_cpu);
```

内部发生的是：ncnn 发现下一层支持 Vulkan，便把 CPU `Mat` 上传成 GPU 张量；连续支持的 Layer 在 GPU 上执行；最终需要交给 CPU 时再下载为 `Mat`。第 22 章会用 `NetPrivate::forward_layer` 源码详细拆解这个过程。

若你串联多个网络或希望手工控制提交，可传递 `VkMat` 与 `VkCompute`：

```cpp
const ncnn::VulkanDevice* vkdev = net.vulkan_device();
ncnn::VkCompute cmd(vkdev);

ncnn::VkMat feature_gpu;
ex1.extract("feature", feature_gpu, cmd);
ex2.input("feature", feature_gpu);
ex2.extract("result", result_gpu, cmd);
cmd.submit_and_wait();
```

这段代码展示的是“多个 GPU 操作合并为一次提交”的思路。对象的所有权、输入/输出名和提交时机仍要按实际模型处理。

### 串联代码里的附加对象是什么

| 名称 | 解释 |
| --- | --- |
| `const ncnn::VulkanDevice* vkdev` | 指向已选择 GPU 的只读指针。`const` 表示这段代码不应修改设备对象，`*` 表示变量保存的是地址而非整份设备副本。 |
| `VkCompute cmd(vkdev)` | 一个“命令记录本”。构造它不等于 GPU 已开始计算；后面的操作只是写入待执行任务。 |
| `VkMat feature_gpu` | 一个将位于 GPU buffer 中的中间特征图。其数据不在普通 CPU 内存里，不能直接用 `float*` 读取。 |
| `extract(..., feature_gpu, cmd)` | 让第一个网络把输出记录为 GPU 张量，并把所需计算追加到 `cmd`。 |
| `input(..., feature_gpu)` | 将该 GPU 张量作为第二个网络的输入，避免先下载到 CPU 再上传。 |
| `submit_and_wait()` | 把命令本交给 GPU 并等待完成。等待后才能安全读取依赖这些命令的 CPU 结果或回收资源。 |

如果第一个网络结束后立刻只需要 CPU `Mat`，可以使用普通 `extract`；`VkMat` 串联主要用于“后面仍有 GPU 工作”的情况。

## Layer 不支持 Vulkan 时会怎样

ncnn 的 GPU 调度可以对不支持 Vulkan 的 Layer 自动走 CPU fallback：需要先把它的输入从 GPU 下载到 CPU，执行 CPU Layer；下一个 GPU Layer 再上传。它保证了模型可运行，但跨边界非常昂贵。

因此评估一个模型前，除了看“能否打开 Vulkan”，还应问：

1. 热点卷积、矩阵乘等 Layer 是否有 GPU 实现？
2. 一次推理中出现几次 CPU↔GPU 边界？
3. 输入和最终输出是否必须回到 CPU？
4. 该设备是否支持期望的 FP16/INT8 路径？

官方 Layer 支持情况和常见故障见 `docs/how-to-use-and-FAQ/FAQ-ncnn-vulkan.md`。

## 上手与排障清单

1. 先让同一模型在 CPU FP32 得到固定正确输出。
2. 确认 Release 库在构建时启用了 `NCNN_VULKAN`。
3. 在目标设备确认驱动、GPU 枚举和设备选择。
4. 只开启 Vulkan，对比输出误差和端到端延迟。
5. 再尝试 FP16、`VkMat` 串联或自定义 allocator；每次只改变一个变量。
6. 出现随机卡顿、pipeline 创建失败或崩溃，优先升级驱动并开启 validation layer。

读完本章，读者应能用自己的话说明：Vulkan 是跨厂商的低开销 GPU API；ncnn 把神经网络算子实现为 compute shader；它的关键成本不只是算子本身，还包括内存位置、命令提交与同步。

## 三个常见误解

**“有独立显卡就一定会使用它。”** 不一定。系统驱动、Vulkan 枚举、ncnn 设备选择和模型 Layer 支持都要成立。

**“Vulkan 是显卡渲染，所以不能算神经网络。”** 不对。Vulkan 同时有图形和计算能力；ncnn 使用的是 compute shader，不需要创建窗口或显示画面。

**“只要把输入转为 VkMat 就完成优化。”** 不对。若下一步要立刻回 CPU，上传下载仍然发生。优化的重点是让数据在最合适的位置连续停留，而不是盲目使用更多 GPU 类型。
