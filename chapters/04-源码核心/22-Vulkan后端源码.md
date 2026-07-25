# 22. Vulkan 后端：命令、资源与混合执行

Vulkan 后端不是“把 C++ for 循环放到显卡上”。它需要显式处理设备、内存、shader、pipeline 和命令提交。ncnn 将这些复杂性集中在 `src/gpu.*`、`src/pipeline.*`、`src/command.*`、`src/simplevk.*` 与 `src/layer/vulkan/`，让应用层仍能使用 `Net` / `Extractor`。

如果还不熟悉 GPU API，请先读[第 0 章](../00-基础概念/00-先修概念与术语.md)的 CPU/GPU/API 部分和[第 10 章](../02-运行与优化/10-Vulkan-GPU.md)的 Vulkan 入门。本章只解释“这些概念在 ncnn 源码中由谁实现”。

## 关键对象的分工

| 对象 | 可把它理解为 | 主要职责 |
| --- | --- | --- |
| `VulkanDevice` | 一张可用显卡的能力描述与资源工厂 | 队列、特性、allocator 获取/归还 |
| `VkMat` / `VkImageMat` | 位于 GPU 的逻辑张量 | 保存 shape、packing 和 GPU 内存句柄 |
| `VkTransfer` | 数据搬运记录器 | 记录 upload / download / copy |
| `VkCompute` | GPU 指令清单 | 记录 dispatch、barrier，提交并等待 |
| `Pipeline` | 已配置的 shader 程序 | 绑定 SPIR-V、specialization、描述符布局 |
| `VkAllocator` | GPU 内存池 | 分配 buffer/image 和 staging 资源 |

这些对象的名称可在 `src/gpu.h`、`src/command.h`、`src/pipeline.h` 中找到。它们把 Vulkan 的显式资源模型封装起来，但并没有消除其生命周期约束。

## 源码中常见的附加名词

| 名词 | 它是什么 | 为什么 ncnn 需要它 |
| --- | --- | --- |
| shader | 运行在 GPU 上的小程序；ncnn 的源码通常是 `.comp` 计算 shader | 真正计算卷积、激活、reshape 等 |
| GLSL | 编写 Vulkan shader 的类 C 语言 | 人类可读的 shader 源码格式 |
| SPIR-V | GLSL 编译后的二进制中间格式 | 驱动以它创建可执行 GPU pipeline |
| pipeline | “shader + 资源绑定规则 + 特化参数”的已准备执行方案 | 避免每次推理都重新解释 shader 配置 |
| dispatch | 启动一批 GPU 并行工作项的动作 | 相当于让 shader 开始处理一块输出区域 |
| workgroup | 一小组能协作的 GPU 工作项 | 可共享局部存储，适合分块计算 |
| local memory | 一个 workgroup 内共享的快速临时存储 | 可减少重复读取权重/输入，但容量有限 |
| descriptor / binding | shader 中“第几个输入/输出资源”的绑定关系 | 让 shader 知道 input、weight、output 在哪里 |
| specialization | 创建 pipeline 时确定的常量配置 | 让同一 shader 适配不同 packing、尺寸或精度 |
| barrier | GPU 内存访问顺序/可见性的栅栏 | 防止下一步在上一步写完前读到旧数据 |
| staging buffer | CPU 与 GPU 之间中转用的内存 | 方便 upload/download，不等同于模型 Blob |

这些名称看似很多，但可归为三类：**算什么**（shader、dispatch、workgroup），**数据在哪**（buffer/image、binding、staging），**何时能用**（pipeline、barrier、submit）。读源码时先把术语放进这三类，就不会迷失。

## GPU Layer 的生命周期

一个支持 Vulkan 的 Layer 通常经历：

```text
load_param / load_model（CPU 侧已有权重）
  → upload_model(VkTransfer)（把权重上传 GPU）
  → create_pipeline(Option)（按 shape/packing/精度创建 pipeline）
  → forward(..., VkCompute&, Option)（记录 dispatch，不一定立刻执行）
  → destroy_pipeline(Option)（释放 pipeline）
```

以 `src/layer/vulkan/` 下的实现为范本：它们要同时考虑 buffer/image、pack1/pack4/pack8、FP16、local memory 等组合。与 CPU Layer 相比，GPU Layer 常把真正计算写在 `src/layer/shader/*.comp`，C++ 负责选 shader 变体、写常量、绑定资源和记录命令。

以最简单的逐元素算子为例，C++ 侧会选择某个 `.comp` 对应的 SPIR-V，创建 `Pipeline`；执行时把输入和输出 `VkMat` 放入 bindings，把 shape 等小参数放入 constants，再调用 `VkCompute::record_pipeline`。shader 的每个 invocation 根据自己的编号读一个位置、计算、写一个位置。卷积更复杂，但控制流程仍是这一套。

## `Extractor` 的混合执行逻辑

`NetPrivate::forward_layer` 有 CPU 和“CPU + GPU Blob”的重载。启用 `use_vulkan_compute` 后，对每个 Layer 大致这样决策：

```text
若 Layer::support_vulkan：
  bottom 在 CPU → record_upload 到 VkMat
  调 GPU forward，记录 compute command
否则：
  bottom 在 GPU → record_download 到 Mat
  调 CPU forward
```

这解释了两个容易误解的事实：

1. ncnn 可以在一张图内混合 CPU/GPU Layer，但这不保证高性能；边界处的传输和同步很贵。
2. `support_vulkan=false` 的算子不等于模型一定失败，但它会形成 CPU fallback 边界。应通过日志、性能测量和 Layer 支持表确认实际路径。

在 `lightmode` 下，上传完成且 CPU 版本不再需要时，CPU Blob 可被释放；下载完成且 GPU 版本不再需要时亦然。前提是引用关系与命令时序都正确。

## buffer、image 与 packing

`VkMat` 常表示 storage buffer，布局更接近线性张量；`VkImageMat` 用 Vulkan image 表示数据，某些设备/算子可从纹理缓存和图像访问中受益。选择由 Layer 和设备能力决定，应用不要随意强制转换。

GPU 要想快，也同样依赖 packing：向量化的 shader 会按 pack4/pack8 读取。若前后 Layer 需求一致，数据不必重排；否则转换 shader 和额外内存会吞掉收益。

## 命令不是立即执行

`record_upload`、Layer 的 GPU `forward`、`record_download` 是往 `VkCompute` 追加命令。只有 `submit_and_wait()`（或相应提交接口）才真正把它们送往队列并等待完成。这个设计允许多个 Layer、甚至多个网络串成一批 GPU 工作，减少无谓同步。

它也带来常见错误：命令还未完成就回收 allocator、读取下载结果，或把一个仍在使用的 `VkMat` 交给下一个请求。调试时应缩短链路、显式等待、开启 validation layer；正确后再做异步流水线。

## 一张实用的决策表

| 现象 | 优先检查 |
| --- | --- |
| 开了 Vulkan 反而更慢 | 小模型、CPU/GPU 来回、shader 未覆盖热点、驱动/降频 |
| 输出为空或出错 | 构建是否含 Vulkan、设备选择、Layer 支持、命令是否提交 |
| 偶发崩溃 | allocator reclaim 时机、命令同步、多线程共享资源 |
| CPU/GPU 结果差异大 | FP16 精度、shader packing、预处理和 fallback 边界 |

读源码时先从 `NetPrivate::forward_layer` 的 GPU 重载看“何时上传下载”，再读一个简单算子如 `src/layer/vulkan/clip_vulkan.cpp`，最后进入卷积 shader。这个顺序能避免一开始陷入 Vulkan API 细节。

## 一次资源生命周期的时间线

```text
CPU 创建/取得 VkAllocator
  → 创建 VkMat，录制 upload 和 compute 命令
  → 提交给 GPU queue
  → GPU 尚在工作：不能读结果、不能回收相关内存
  → submit_and_wait 返回：结果已完成，可下载/复用/回收
```

普通 CPU 代码常是“函数返回就表示计算结束”；Vulkan 则常是“函数返回只表示命令写好了”。把这个差异记牢，就能理解为何 GPU bug 经常表现为偶发、随机或只在快设备上出现。

## 为什么 shader 有很多变体

同一卷积在 pack1/pack4、FP32/FP16、buffer/image、不同 local memory 能力下，最优线程划分不同。ncnn 预备多个 shader 或 specialization，让 `create_pipeline` 根据设备和 shape 选一条。变体多是为了适配硬件，不是同一算子有多种数学答案；它们都必须与 CPU 基准结果在容差内一致。
