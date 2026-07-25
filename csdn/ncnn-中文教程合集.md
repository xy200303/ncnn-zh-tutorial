<!--
CSDN 发布信息
标题：ncnn 中文教程合集：从部署入门到源码核心
分类：人工智能
标签：ncnn、C++、模型部署、深度学习、Vulkan
摘要：一份面向中文开发者的 ncnn 系统教程，覆盖模型转换、C++ 推理、输入输出、性能优化、量化、Vulkan、自定义层与运行时源码。
封面建议：深色技术风格，主体文字为“ncnn 中文教程”，辅以 CPU、GPU 和神经网络连线元素；避免使用 ncnn 官方 Logo。
-->

# ncnn 中文教程合集：从部署入门到源码核心

> 这是一份面向中文开发者的 ncnn 部署与源码学习教程。内容从模型转换和第一次 C++ 推理讲起，逐步进入输入输出、性能优化、量化、Vulkan、自定义层和运行时源码。
>
> 本文是独立的社区教程，不是 Tencent/ncnn 官方文档，也未获官方背书。实际开发请以 [ncnn 官方仓库](https://github.com/Tencent/ncnn) 与当前版本文档为准。

## 阅读说明

- 教程默认以 CPU、FP32 先跑通，再逐步开启多线程、Vulkan、FP16 或 INT8；这样最容易定位问题。
- 文中的源码路径以 ncnn 主线源码为参考。构建选项、转换工具和算子支持可能随版本变化。
- 本文不包含模型权重或 ncnn 源码；运行示例时请自行获取并构建 ncnn。

## 目录

1. 基础概念：第 0–1 章
2. 快速部署：第 2–5 章
3. 运行与优化：第 6–10 章
4. 实践与扩展：第 11–15 章
5. 源码核心：第 16–23 章

---

## 正文

## 0. 先修概念与术语：读 ncnn 前先把名词说成人话

ncnn 的源码会同时出现 C++、深度学习、CPU 优化和 GPU API 名词。它们大多不是额外负担，而是同一件事的不同层：**把训练好的数学计算，可靠而快速地运行在某台设备上。** 本章不要求编程基础，目的是让后续章节每个术语都有落点。

### 从一张图片到一个结果

假设应用要识别一张猫图，完整链路是：

```text
相机/JPEG 图片（像素）
  → 预处理（缩放、颜色转换、归一化）
  → 输入张量
  → 神经网络的很多算子（卷积、激活、矩阵乘……）
  → 输出张量
  → 后处理（取最大类别、画检测框、NMS……）
  → 给用户的结果
```

**推理（inference）**就是这条“已训练模型拿输入算输出”的过程。与之相对的**训练（training）**会根据大量样本调整权重，需要反向传播、梯度和优化器；ncnn 主要做推理，不承担训练框架的角色。

### 模型、网络图、Layer、权重分别是什么

| 术语 | 人话解释 | 在 ncnn 中的对应 |
| --- | --- | --- |
| 模型 | 已经学好的一整套计算规则和数字参数 | 一对 `.param` + `.bin`，或加载后的 `Net` |
| 网络图 / computational graph | 这些计算步骤的连接关系 | `.param` 中的 Layer 与 Blob 连接 |
| Layer / 算子 / operator | 一道具体工序，如卷积、ReLU、reshape | `src/layer/` 下的类 |
| 权重 / weight | 训练得出的数字参数 | `.bin` 中的数据，如卷积核、bias |
| 激活 / feature / 特征图 | 数据经过某层后的中间结果 | 推理中的 `Mat` / Blob |
| Blob | 图中一条“数据线” | 连接 Layer 的张量槽位 |

把网络图想成工厂：Layer 是机器，Blob 是传送带上的货物，权重是机器内部调好的刻度。模型文件既要记录“机器如何连接”，也要记录“每台机器的刻度是多少”。

### 张量与 `Mat`：为什么不是普通数组

**张量（tensor）**只是“带形状的多维数字表”。一张 RGB 图片可看成宽 × 高 × 3 个数字；卷积后的结果还会有几十或几百个通道。

`ncnn::Mat` 是 ncnn 保存 CPU 张量的 C++ 类。它除了数据地址，还知道宽高通道、数据类型、对齐方式、是否与其他 Mat 共用内存。`VkMat` 是相同逻辑张量放在 GPU buffer 中的表示；`VkImageMat` 则放在 GPU image 中。它们不是不同算法，而是数据位于不同地方。

后续看到 `w/h/c` 时，可先理解成：

```text
w = width（宽）
h = height（高）
c = channel（通道数）
```

但 ncnn 的内部真实内存布局还考虑通道对齐和 packing；第 19 章会说明为什么不能简单按 HWC 数组下标访问。

### CPU、线程、SIMD：一台 CPU 怎样加速

**CPU**擅长复杂控制逻辑和少量到中等规模计算。一个 CPU 有多个**核心（core）**，应用可用多个**线程（thread）**让不同核心同时工作；OpenMP 是 C/C++ 中常用的并行工具，ncnn 可用它并行处理多个输出通道。

**SIMD** 是 Single Instruction, Multiple Data（单指令、多数据）：一条指令同时处理多个数字。例如 NEON（ARM）、SSE/AVX（x86）、RVV（RISC-V）都是不同 CPU 的 SIMD 能力。ncnn 的 `elempack`、权重重排和平台专用 Layer 都在为 SIMD 准备连续、对齐的数据。

SIMD 不等于多线程：SIMD 是一个核心内部“一次做多份相同小计算”，多线程是多个核心“同时干不同部分”。两者可叠加。

### GPU、驱动和 API：谁负责什么

**GPU** 有大量适合重复小计算的并行执行单元，适合大规模卷积和矩阵计算。它不自动知道你的模型；应用必须通过一个 **API（应用编程接口）** 下达命令。

**驱动（driver）**是操作系统与显卡厂商提供的软件，负责把 API 的通用命令翻译为当前硬件能执行的指令。没有匹配驱动，程序即使包含 Vulkan 代码也无法正常使用 GPU。

**Vulkan** 是跨厂商 GPU API 标准，既可做图形渲染，也可通过 compute shader 做通用计算。第 10 章解释它的队列、命令、同步和 ncnn 用法；第 22 章再进入实现源码。

### 精度与数据类型：FP32、FP16、BF16、INT8 是什么

计算机用有限位数表示实数。不同表示的“位数”决定内存、速度和误差：

| 名称 | 含义 | 直观取舍 |
| --- | --- | --- |
| FP32 | 32 位浮点数，C++ 的 `float` 常用表示 | 最常见、稳定，内存较大 |
| FP16 | 16 位浮点数 | 内存更小、部分硬件更快，范围/精度较弱 |
| BF16 | 16 位浮点数的另一种格式 | 指数范围接近 FP32，尾数精度较低 |
| INT8 | 8 位整数配合 scale 近似实数 | 最省内存，需量化和校准 |

**量化（quantization）**就是把原来的浮点数字映射为更少位的表示，并保存必要 scale。它不是魔法压缩：可能造成精度损失，所以要用代表性数据验证。第 9 章会详细展开。

### 源码、编译、库、SDK：为什么要 CMake

| 术语 | 是什么 | 为什么会出现在 ncnn |
| --- | --- | --- |
| 源码 | 人能读的 `.cpp`、`.h`、`.comp` 文件 | 本仓库的 `src/` 与 `tools/` |
| 编译器 | 把 C++ 源码变成机器可执行代码的程序 | MSVC、Clang、GCC 等 |
| 链接 | 把多个编译产物合成库或可执行文件 | 让应用能调用 ncnn |
| 静态库 / 动态库 | 前者编入应用，后者运行时加载 | 影响包体、部署方式 |
| SDK | 给应用使用的头文件、库、CMake 配置等集合 | `cmake --install` 产物 |
| CMake | 生成构建工程的工具 | 决定是否编译 Vulkan、INT8、示例等 |
| toolchain | 面向某平台的编译器、系统库和规则组合 | 交叉编译 Android、iOS、RISC-V 时需要 |

因此 `-DNCNN_VULKAN=ON` 的含义是“构建时把 Vulkan 相关源码编进库”，不是“现在立刻让所有模型在 GPU 执行”。构建期能力与运行期选择是两件事。

### 模型转换工具：PyTorch、ONNX、pnnx

PyTorch 是常用训练框架；ONNX 是一种交换模型图的开放格式；**pnnx** 是 ncnn 推荐的转换工具，可将 PyTorch 或 ONNX 形式转换为 ncnn 模型。它要解决的问题是“训练框架表达的图，如何变成 ncnn 已支持且高效的 Layer 组合”。

转换成功只说明格式转换完成，不说明部署结果一定正确。输入预处理、动态 shape、模型外后处理，以及未支持算子仍需验证。

### ncnn 的三个最常用对象

```text
Net        = 已加载的模型本体，包含网络图和权重
Extractor  = 一次推理的工作台，保存这次的输入和中间结果
Mat        = 工作台上传递的一份张量数据
```

实际应用通常“一个 Net 长期复用，每次请求创建一个 Extractor，输入输出使用 Mat”。这条关系贯穿后续所有 API 和源码章节。

### 如何使用这本书

第一次遇到术语，不必一次背完。只要先回答四个问题：它是数据、代码、硬件能力还是配置？它在哪个阶段发生（构建、加载、推理）？它解决的瓶颈是什么？代价是什么？正文会在首次使用处再结合具体场景解释。

### 把整个项目放进五个阶段

如果后面目录太多，可以先把任何文件归入下面五个阶段：

```text
1. 训练：在 PyTorch 等框架中学出权重
2. 转换：pnnx 把训练图翻译成 ncnn 能认识的模型
3. 构建：CMake 把 ncnn 源码编成适合目标设备的库
4. 推理：应用用 Net / Extractor / Mat 计算一次输入
5. 优化：用 SIMD、线程、内存池、量化或 Vulkan 降低成本
```

例如 `.bin` 属于第 2 阶段的产物，在第 4 阶段被加载；`NCNN_VULKAN` 是第 3 阶段的构建选择，`use_vulkan_compute` 是第 4 阶段的运行选择。把阶段分清，很多“为什么设了开关没效果”的问题就已经有答案。

## 1. 认识 ncnn：它解决什么问题

### 一句话定义

ncnn 是一个以**部署推理**为核心的 C++ 神经网络框架：把已经训练好的模型放到手机、嵌入式设备、PC 或浏览器侧执行。它不负责训练，也不依赖 Python、PyTorch 或 CUDA 才能运行。

它适合“输入一张图片/一段音频，尽快得到分类、检测、分割或特征”的场景。仓库根目录的 `examples/` 包含 YOLO、OCR、Whisper、ArcFace 等端到端示例。

### 和训练框架的分工

```text
训练：PyTorch / TensorFlow
       │ 导出
转换：pnnx（推荐）
       │ .param + .bin
部署：ncnn C++ API
       │
CPU SIMD 或 Vulkan GPU 推理
```

训练框架强调自动求导和实验效率；ncnn 则强调运行时很小、依赖少、启动和推理可控。TensorRT 在 NVIDIA GPU 上通常有很高上限；ncnn 的长处是跨平台，尤其是 Android/ARM 和不方便携带庞大运行时的环境。

### ncnn 的三层结构

1. **应用层**：你编写的摄像头、图片、音频和后处理代码。
2. **运行时**：`Net` 加载模型，`Extractor` 负责一次推理，`Mat` 保存数据。
3. **算子与后端**：通用 CPU Layer，以及 ARM、x86、RISC-V、LoongArch、Vulkan 的优化实现。

读源码时可先从 `src/net.h`、`src/mat.h`、`src/option.h` 开始；不要一开始就进入某个汇编或 shader 文件。

### 先建立正确预期

- ncnn **不是**“加载任意模型就自动正确”的黑盒。输入尺寸、颜色通道、归一化和输出后处理必须和训练保持一致。
- GPU 不一定更快。小模型、频繁 CPU/GPU 拷贝或驱动异常时，CPU 可能更合适。
- 性能优化是一个渐进过程：正确性 → 基线 → 并发/内存 → 低精度/硬件后端。

下一章先把库构建出来，再用一个最小程序验证这条链路。

### ncnn 帮你做什么，不帮你做什么

ncnn 帮你加载模型、分配中间张量、调用 CPU/GPU 算子并返回输出；它不会替你猜测业务含义。比如检测模型输出的几千个数字，ncnn 不知道哪个是置信度、哪个是坐标，也不知道你希望怎样画框。训练时的数据增强、词表、音频特征、NMS 等也常在模型图外，需要应用自己实现。

把 ncnn 看成一台高效的“计算发动机”最合适：发动机负责把燃料变成动力，路线、刹车和目的地仍由整车应用决定。开始项目时先写下模型的输入/输出契约，比先研究任何优化开关都更有价值。

### 一个真实项目的最小里程碑

第一天只追求“固定图片得到正确输出”；第二天把输入输出接入真实业务；第三天再测速度和内存。许多项目反过来先上摄像头、线程、GPU，最后很难判断问题来自模型、图像还是并发。这个顺序贯穿全书。

## 2. 构建与集成：得到可用 SDK

### 构建前的选择

最常用的 CMake 开关在根目录 `CMakeLists.txt` 中：

| 选项 | 含义 |
| --- | --- |
| `NCNN_VULKAN` | 编入 Vulkan 计算后端 |
| `NCNN_BUILD_EXAMPLES` | 编译示例，适合首次验证 |
| `NCNN_BUILD_TOOLS` | 编译转换/优化/量化工具 |
| `NCNN_OPENMP` | CPU 多线程支持 |
| `NCNN_INT8` | INT8 推理和后训练量化工具 |
| `NCNN_PYTHON` | 构建 Python API |

初学者建议先开示例和工具。发布到受限设备时，再根据实际能力裁剪功能。

### Windows（Visual Studio）示例

在 Visual Studio 开发者命令行中执行：

```powershell
cmake -S . -B build -A x64 `
  -DNCNN_BUILD_EXAMPLES=ON `
  -DNCNN_BUILD_TOOLS=ON `
  -DNCNN_VULKAN=ON
cmake --build build --config Release --parallel
cmake --install build --config Release --prefix install
```

若只需要 CPU，删去 `-DNCNN_VULKAN=ON`。若 CMake 报 Vulkan 找不到，不要绕过错误强行链接：先安装匹配显卡驱动和 Vulkan SDK，或明确使用 CPU 构建。

### Linux / macOS 的基本命令

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DNCNN_BUILD_EXAMPLES=ON -DNCNN_VULKAN=ON
cmake --build build --parallel
cmake --install build --prefix ./install
```

Linux 上可用 `vulkaninfo` 确认驱动是否真的可用。Android、iOS、WebAssembly、RISC-V 等交叉编译请从 `toolchains/` 选择对应 toolchain；不要把宿主机编译产物直接复制到目标架构。

### 在自己的 CMake 项目中使用

安装后可通过 `find_package` 或直接引用安装目录的头文件和库。概念上需要：

```cmake
find_package(ncnn CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE ncnn)
```

具体目标名和路径以安装生成的 CMake package 为准。应用还必须把 `.param`、`.bin` 作为运行时资源一并打包；它们不是编译进可执行文件后就自动存在。

### 验收构建

先运行 `examples/squeezenet`，再运行 `benchmark/benchncnn`。这一步同时验证：动态库可加载、模型路径正确、CPU 指令集路径正常，以及（如果启用）Vulkan 设备可见。官方的完整平台说明见 `docs/how-to-build/how-to-build.md`。

### 把构建命令翻译成人话

`cmake -S . -B build` 中，`-S .` 表示“源码在当前目录”，`-B build` 表示“把生成的工程、缓存和编译中间文件放进 `build`”。这就是为什么不建议把编译产物散落在源码目录：删除或重建 `build` 不会伤到源码和模型。

`-D名字=值` 是向 CMake 传配置，例如 `-DNCNN_VULKAN=ON`；`--config Release` 选择优化后的发布配置。Debug 版本会保留更多调试信息、关闭一些优化，适合查问题，不适合拿来判断手机上的真实推理速度。

### 集成时最容易漏的三样东西

1. **库文件**：链接阶段让程序能调用 ncnn。
2. **运行时动态库**：若使用动态库，运行设备也要能找到它。
3. **模型资源**：`.param`、`.bin`、标签字典等必须随应用安装。

“电脑上能运行、打包后找不到模型”通常不是 ncnn 算法错误，而是第三项没有放进应用资源目录。先把启动时打印的模型绝对路径写入日志，可节省大量时间。

## 3. 模型转换：从 PyTorch / ONNX 到 ncnn

### 推荐路径：pnnx

当前推荐流程是 PyTorch/ONNX → **pnnx** → ncnn，而不是把 ONNX 当作唯一中间格式。pnnx 能直接处理许多 PyTorch 模型，并会进行图优化。

```python
import torch
import pnnx

model = MyModel().eval()
x = torch.rand(1, 3, 224, 224)
pnnx.export(model, "model.pt", (x,))
```

输出通常包含 `model.ncnn.param` 和 `model.ncnn.bin`。也可直接执行：

```bash
pnnx model.pt
## 或
pnnx model.onnx
```

仓库的 `docs/how-to-use-and-FAQ/use-ncnn-with-pytorch-or-onnx.md` 给出了完整的官方流程。

### 转换前的四项检查

1. `model.eval()`：关闭 Dropout，使用 BatchNorm 的推理行为。
2. dummy input：shape、dtype、输入数量和真实部署一致。
3. 动态输入：明确你需要支持哪些尺寸；不要只用一个输入尺寸验证。
4. 后处理：NMS、tokenizer、resize、decode 等往往不在模型图中，必须由应用实现或确认已导出。

### 转换后如何验证

不要只看“命令成功”。准备固定输入，在 PyTorch 和 ncnn 中比对输出：

1. 先比较输出 shape、类别编号、检测框数量等高层结果。
2. 再比较浮点输出的最大绝对误差/相对误差。
3. 若不一致，导出或提取中间结果，找到第一个发生偏差的层。

最常见的问题不是算子本身，而是 RGB/BGR、归一化、插值算法、padding 或输出后处理不同。

### 旧工具与优化工具

`tools/` 仍包含 Caffe、ONNX、Darknet、MXNet 等转换工具，以及 `ncnnoptimize`、`ncnn2mem`、量化工具。对于 pnnx 已产生的 ncnn 图，一般不必重复执行旧式优化；先检查 pnnx 产物和实际精度。

### 为什么“转换”像翻译，而不是复制文件

训练框架中的 `Conv2d`、`LayerNorm`、动态控制流和自定义 Python 代码，不一定能逐字搬到手机。转换器做的是翻译：把原图中的算子、常量和形状关系改写为 ncnn 已实现的 Layer；能合并的步骤会合并，不能表达的步骤则会报不支持或需要改模型。

因此遇到转换失败时，先问“原模型里哪一层或哪段动态逻辑没有 ncnn 对应物”，而不是只反复换命令。解决方向通常是升级 pnnx、替换不兼容算子、导出更稳定的模型版本，或实现自定义 Layer。

### 建议保存的转换档案

为每次发布保存：原模型版本、pnnx 命令和版本、dummy input shape、产出的 param/bin、固定输入和对齐结果。这样线上发现精度回归时，能回答“模型到底变了什么”，而不是重新猜一遍转换过程。

## 4. 第一次 C++ 推理

### 最小骨架

```cpp
#include "net.h"

ncnn::Net net;
if (net.load_param("model.ncnn.param") != 0) return -1;
if (net.load_model("model.ncnn.bin") != 0) return -1;

ncnn::Mat input(224, 224, 3);  // 此处填入真实数据
ncnn::Extractor ex = net.create_extractor();
ex.input("in0", input);

ncnn::Mat output;
if (ex.extract("out0", output) != 0) return -1;
```

这段代码中的 `in0`、`out0` **不是固定名字**。它们来自模型的输入输出 Blob 名称；可查看 `.param` 文件的 `Input` 行和最终输出层，或查看 pnnx 导出的说明。

### 三个核心对象

| 对象 | 生命周期 | 职责 |
| --- | --- | --- |
| `ncnn::Net` | 应用长期持有 | 保存网络拓扑、权重、运行配置 |
| `ncnn::Extractor` | 每次请求/每帧创建 | 保存输入和该次推理的中间状态 |
| `ncnn::Mat` | 数据流经时存在 | 保存输入、特征图、输出 |

`Extractor` 是有状态的：处理不同图片时应创建新的 Extractor，而不是不加理解地复用旧对象。创建它通常很轻量。

### 读输出时的注意点

输出可能是分类分数、`N×6` 检测结果、分割 mask、多个尺度特征或 token。ncnn 只负责给出模型输出；阈值过滤、NMS、坐标映射、argmax 和解码要按模型定义实现。

如果要把输出交给普通连续数组，先确认维度、`elempack` 和通道步长。可使用 `reshape` 展平，或按 `channel()` 逐通道读取；不要假定所有 `Mat` 都是一段无间隙的 HWC 内存。

### 常见返回值策略

所有 `load_*`、`input`、`extract` 的返回值都应检查。失败时优先记录模型路径、Blob 名、输入 shape 和当前选项；这比只打印“inference failed”更容易诊断。

### 把这段代码想成一次做菜

`Net` 像已经装好食材和菜谱的厨房；`Extractor` 是这一次做菜拿出的操作台；`input` 把原料放到指定位置；`extract` 要求拿到某道成品。操作台上会临时出现切好的菜和半成品，任务结束后由 Extractor 清理。

这个类比也说明了为什么 `Net` 可以长期保存，而不同图片要使用不同 Extractor：换一道菜可以共享菜谱，却不应和上一道菜共用正在切的半成品。

### 最小验证不要省略

首次跑通时，打印 `output.dims`、`output.w/h/c` 和前几个数值；分类任务还应打印最大分数及其索引。若输出全 0、全 NaN 或 shape 意外，先停在这里排查，不要急着接 UI。一个可重复的固定输入是后续 GPU、量化和多线程验证的“标准答案”。

## 5. 输入、输出与预处理

### 预处理必须复刻训练

模型“识别不对”时，最先检查的应是输入，而不是怀疑 ncnn。训练阶段定义了颜色通道、缩放、裁剪、均值和方差；部署必须逐项复刻。

```cpp
ncnn::Mat in = ncnn::Mat::from_pixels_resize(
    bgr.data, ncnn::Mat::PIXEL_BGR, width, height, 224, 224);

const float mean[3] = {103.94f, 116.78f, 123.68f};
const float norm[3] = {0.017f, 0.017f, 0.017f};
in.substract_mean_normalize(mean, norm);
```

以上均值和缩放**只是示例**，不可照搬到任意模型。PyTorch 常见 `ToTensor + Normalize(mean, std)` 需换算到像素 0–255 的表达式；详细公式见 `docs/how-to-use-and-FAQ/FAQ-ncnn-produce-wrong-result.md`。

### 四个经常混淆的点

| 项目 | 必须确认的内容 |
| --- | --- |
| 通道 | RGB、BGR、RGBA、灰度；必要时用 `PIXEL_BGR2RGB` |
| 几何 | resize、等比例 letterbox、center crop、旋转方向 |
| 数值 | 是否先除以 255，mean / std 的单位是什么 |
| 内存 | `from_pixels*` 需要连续像素缓冲；OpenCV ROI 先 `clone()` |

检测模型常要求 letterbox；推理后要把检测框按 padding 和缩放比例映射回原图。直接把 640×480 拉伸为 640×640 会改变目标长宽比，准确率可能明显下降。

### `Mat` 的形状

`Mat` 支持 1D、2D、3D、4D 张量。常见图像特征图可理解为 `c × h × w`，构造函数的参数则是 `(w, h, c)`。因此输入图像宽高不要写反。

通道内存可能为对齐保留间隙；访问第 `q` 个通道应使用 `mat.channel(q)`。一维数组、矩阵、特征图的行为不同，读取前先打印 `dims/w/h/d/c/elempack`。

### 输出和后处理

建立“模型输出契约”：输出 Blob 名、shape、数值含义、阈值、坐标系、是否已 sigmoid/softmax、是否需要 NMS。把这份契约写在项目代码旁，模型升级时才能安全验证。

分类通常取最大分数；检测通常要解析候选框、过滤置信度、做 NMS；分割通常做 argmax 或阈值化。不要把某个 YOLO 示例的后处理直接套到另一个模型。

### 用数字理解归一化

相机给出的红色像素通常是 0 到 255 的整数；训练代码可能先把它变成 0 到 1，再减均值、除标准差。假设训练写的是 `(R / 255 - 0.5) / 0.5`，部署端等价于 `(R - 127.5) / 127.5`。这就是 `substract_mean_normalize(mean, norm)` 中 mean/norm 的来源，不是随意试出的“调参”。

当模型结果不对，挑一个固定像素，在 Python 和 C++ 中手算预处理后的三个通道值。这个朴素办法往往比盯着整张输出图更快发现 RGB/BGR 或 255 缩放错误。

### 何谓 NMS

检测器经常对同一个人给出多个重叠框。NMS（Non-Maximum Suppression，非极大值抑制）会保留分数最高的框，删除与它重叠过多的候选框。它通常在 ncnn 图外的应用代码中运行，阈值、类别是否独立处理、坐标是否已经回映射都必须与原模型一致。

## 6. 模型文件与网络图

### `.param`：可读的网络图

文本 `.param` 的开头是 magic number `7767517`，下一行给出层数与 Blob 数。之后每一行描述一层：

```text
[层类型] [层名] [输入数] [输出数] [输入 Blob...] [输出 Blob...] [key=value 参数...]
```

示例：

```text
Input       in0   0 1 in0
Convolution conv1 1 1 in0 conv1 0=16 1=3 2=1 3=1
ReLU        relu1 1 1 conv1 out0
```

参数使用整数 key，而不是冗长字段名。每种 Layer 的 key 含义由 `docs/developer-guide/operation-param-weight-table.md` 定义。不要手改 `.param` 后却忘记它与 `.bin` 权重读取顺序的关系。

### `.bin`：连续的权重流

`.bin` 是按 Layer 读取顺序排列的二进制权重块。每块可能包含存储类型 flag、原始权重和 32 位对齐 padding。权重可为 FP32、FP16 或量化形式；层的 `load_model()` 知道应读取多少数据。

因此 `.bin` 不可像普通图片或 JSON 那样随意编辑。若需要嵌入资源，可使用 `ncnn2mem`，或使用 `Net` 的内存/平台资源加载接口。

### Blob、Layer 与执行图

Layer 是计算节点，Blob 是节点之间流动的张量。一层可有多个输入/输出；同一个 Blob 也可被多个后继层使用。`extract("out0")` 并不意味着网络必须无条件从头到尾执行：运行时会按目标输出的依赖关系调度需要的层。

这也解释了两个现象：

- 提取中间 Blob 是调试模型的有效办法。
- 在 `lightmode` 下，当前 Layer 取用完输入槽后可释放中间 Blob；若另一条分支后来仍需它，执行器会沿依赖重新计算，而不是长期保留所有分支数据。

### 如何查看一张陌生模型

1. 打开 `.param`，找 `Input` 行和末端未被消费的 Blob。
2. 查关键层的参数表，确认卷积、reshape、permute、输出层的语义。
3. 用固定输入打印输出 shape，并和原框架对照。
4. 有问题时按 Layer 拆分验证，不要只比最终类别。

官方格式说明见 `docs/developer-guide/param-and-model-file-structure.md`。

### 用一行 param 做阅读练习

看到下面一行时，不必被数字吓到：

```text
Convolution conv1 1 1 in0 conv1 0=16 1=3 3=1 4=1
```

可按空格拆读：类型是 `Convolution`；层名是 `conv1`；有 1 个输入和 1 个输出；输入 Blob 是 `in0`、输出 Blob 是 `conv1`；后面的 key/value 是该层参数。至于 `0=16` 是否表示输出通道、`1=3` 是否表示核大小，不靠猜，而是查参数表。

这套“先看连接、再查参数含义”的读法适用于任何陌生模型。不要从二进制 `.bin` 猜网络结构；结构在 `.param`，`.bin` 只是按约定存放的数字流。

## 7. 执行、线程与内存

### 为什么有 `Net` 和 `Extractor`

`Net` 保存可共享的模型；`Extractor` 保存本次推理输入、Blob 缓存和运行过程。因此并发服务应当是“一个已加载的 Net + 每个任务一个 Extractor”。不要让多个线程争用同一个 Extractor。

```cpp
ncnn::Net net;
net.load_param(param_path);
net.load_model(bin_path);

// 每一张图 / 每一个请求
ncnn::Extractor ex = net.create_extractor();
ex.set_num_threads(4);
ex.set_light_mode(true);
```

线程数并非越大越快：它会与应用其他线程、摄像头、UI、大小核调度竞争。应在目标设备上以端到端延迟和功耗测试决定。

### `Option`：运行时开关箱

`Net::opt`（定义于 `src/option.h`）包含卷积算法、线程、INT8、FP16、BF16、packing、Vulkan 等选项。必须在加载模型和创建 pipeline 前设置那些会影响模型资源或后端的选项，例如 Vulkan。针对单个 Extractor 的轻量选项可用其 setter 设置。

遇到数值问题时，先建立 FP32 CPU 基线，再逐项关闭：

```cpp
net.opt.use_fp16_packed = false;
net.opt.use_fp16_storage = false;
net.opt.use_fp16_arithmetic = false;
```

### 内存来源

默认情况下 ncnn 为 Blob、workspace 和权重选择相应 allocator。`PoolAllocator` 会复用已释放块，降低反复申请的开销；`UnlockedPoolAllocator` 适用于你能保证外部线程安全的场景。自定义 allocator 的做法见 `docs/developer-guide/custom-allocator.md`。

对内存问题的排查顺序：先测峰值、确认输入是否意外放大，再检查 `lightmode`、多 Extractor 并发数、预处理缓存和 GPU staging buffer。不要只盯模型文件大小——激活特征图常常才是峰值来源。

### packing 不是“多一维”

`elempack=4` 表示一个逻辑元素中打包 4 个标量，通常映射 SIMD 寄存器。它能提升算子吞吐，但也要求正确处理 shape 和转换成本。常见 3D 特征图会沿通道轴 packing；详情见 `docs/developer-guide/element-packing.md`。

### 线程数为何会让延迟变差

四核设备开四个推理线程，并不等于“刚好用满四核”。系统还有 UI、相机、解码、垃圾回收等工作；大核和小核速度也不同。线程过多会带来调度、同步和缓存争用，手机还可能因发热降频。

实际做法是固定输入，分别测试 1、2、4 等线程数，并在业务真实负载下看 P95 延迟。平均值变小但偶发卡顿变多时，交互型应用未必更好。`num_threads` 是资源预算，不是越大越好的性能档位。

## 8. 性能优化方法

### 先测量，再优化

优化的第一条规则是：在**真机、真实输入、Release 构建**上测量。仓库的 `benchmark/benchncnn` 可提供基准参考，`NCNN_BENCHMARK` 可输出逐层耗时信息。至少记录：首帧、平均值、P95、峰值内存、功耗/温度和精度。

### 推荐优化顺序

1. **修正输入和后处理**：错误的重复 resize 或 CPU NMS 常比网络更慢。
2. **合理线程数**：测试 1、半核、全核及应用实际并发下的数据。
3. **模型级优化**：选择更小网络、合并前后处理、固定合理输入尺寸。
4. **图优化**：使用 pnnx 的输出；旧模型可评估 `ncnnoptimize`。
5. **低精度**：先 FP16/BF16，再做有校准集的 INT8。
6. **Vulkan**：确认整个热点子图能留在 GPU，再测真实收益。

### 卷积算法为何要可选

`Option` 中可开启 Winograd、SGEMM 卷积等路径。Winograd 常适合特定小核卷积，能减少乘法；SGEMM 将卷积转为矩阵乘以利用高效内核。但两者都有重排/临时内存成本，不能脱离 shape 和设备谈“必然更快”。

### 避免三类伪优化

- 只测单层 kernel，忽略上传、下载、resize 和后处理。
- 只测冷机一次，忽略缓存预热与手机降频。
- 只报平均延迟，掩盖偶发卡顿和内存抖动。

建立一份可重复的 benchmark 脚本和固定输入集。每次改模型、编译器、驱动或开关后，都同时比较速度、内存和结果误差。

### 什么是 P50、P95 和首帧

把多次耗时从小到大排序：P50 是中间值，代表典型体验；P95 表示 95% 请求都不超过它，能反映偶发卡顿；首帧是模型刚加载、缓存未热、GPU pipeline 可能刚创建时的首次耗时。只报平均值，很容易掩盖少数但用户能感知到的长卡顿。

优化时先明确目标：离线批处理看吞吐量，拍照应用看单张延迟，实时预览看 P95 和功耗。不同目标可能给出完全不同的线程数、CPU/GPU 和模型尺寸选择。

## 9. 量化与低精度推理

### 三种常见降精度路线

| 路线 | 优点 | 主要风险 |
| --- | --- | --- |
| FP16 storage | 权重/激活占用更小 | 仅存储降精度，仍要验证溢出 |
| FP16 arithmetic | 计算通常更快 | 精度和动态范围更受限 |
| INT8 后训练量化 | 模型小、部分平台吞吐高 | 校准质量决定精度 |

BF16 的指数范围更接近 FP32，尾数较短；它是另一种折中方式。是否可用取决于目标 CPU/GPU 和构建选项。

### INT8 的标准流程

对非 pnnx 的传统模型，官方流程是：

```bash
ncnnoptimize in.param in.bin opt.param opt.bin 0
ncnn2table opt.param opt.bin imagelist.txt model.table \
  mean=[104,117,123] norm=[0.017,0.017,0.017] \
  shape=[224,224,3] pixel=BGR thread=8 method=kl
ncnn2int8 opt.param opt.bin int8.param int8.bin model.table
```

校准集要接近真实数据分布；文档建议图像校准使用足够多的验证样本。`mean/norm/shape/pixel` 必须和部署预处理一致，否则 scale 没有意义。

### 验证和混合精度

量化后比较的不只是 Top-1：检测要看 mAP、召回率和框偏差，语音/文本要看任务指标。若某层特别敏感，可在 table 中保留该层 FP32，形成混合精度模型。

LLM 的权重量化是另一条路径：仓库提供 `ncnnllm2table`、`ncnnllm2int`，可做 INT4/INT6/INT8 块量化；它不等同于图像模型的激活 INT8 校准。完整命令见 `docs/how-to-use-and-FAQ/quantized-int8-inference.md`。

### 用尺子理解 scale

INT8 只能保存有限的整数范围。量化相当于给一段真实数值挑一把尺子：例如用一个 scale 规定“整数 10 代表真实值 0.25”。尺子太粗，小差异会被抹掉；尺子范围太窄，大值会饱和。校准集的作用就是观察真实输入下每层数值通常落在哪里，帮每层选合适尺子。

这也解释了为什么拿几张随机图片校准往往不可靠：它们可能没有覆盖暗光、小目标、罕见类别等真实数值分布。量化后的验证应该使用任务指标，而不是只比较文件体积。

## 10. Vulkan GPU 推理：从“Vulkan 是什么”讲起

这一章先不看 ncnn API。先回答三个问题：**Vulkan 是什么？它为什么能做神经网络推理？什么时候值得把模型交给它？** 理解这些概念后，`net.opt.use_vulkan_compute = true` 才不只是一个神秘开关。

### Vulkan 是什么

Vulkan 是 Khronos 制定的一套**跨平台、低开销的图形与通用计算 API 标准**。它不是显卡、不是驱动、也不是 NVIDIA 专属技术；Intel、AMD、NVIDIA、Qualcomm、ARM 和 Apple 的设备可通过各自驱动提供 Vulkan 能力（Apple 通常经由 MoltenVK 映射到 Metal）。

可以把它理解为“应用向 GPU 下达工作指令的一门标准语言”：

```text
你的程序
  └─ Vulkan API：创建资源、录制命令、提交任务
       └─ 显卡厂商驱动：把标准命令翻译给具体 GPU
            └─ GPU：大量小核心并行执行
```

OpenGL 更偏传统图形渲染，许多状态由驱动隐式管理；Vulkan 则要求应用显式描述内存、资源状态、命令和同步。这让使用门槛更高，却能减少驱动猜测和运行时开销，也更适合需要稳定控制的计算任务。

### Vulkan 不只用来画图：什么是 compute shader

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

### 为什么 ncnn 选择 Vulkan，而不只支持 CUDA

CUDA 在 NVIDIA GPU 上很成熟，但只能用于 NVIDIA；Metal 主要属于 Apple 平台；OpenCL 在一些移动平台的运行时可用性和部署策略存在限制。ncnn 面向手机、嵌入式和桌面端，选择 Vulkan 的核心原因是**一套后端覆盖多个厂商和操作系统**。

这不意味着 Vulkan 必然胜过 CUDA/TensorRT。CUDA/TensorRT 在 NVIDIA 专用环境中常有更丰富的深度学习生态和更高优化上限；ncnn Vulkan 解决的是“在不绑定单一显卡厂商的前提下，尽量使用设备 GPU”这一部署问题。

### GPU 推理的最小心智模型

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

### ncnn 如何把这些概念包装起来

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

### 设备能力：为什么同为 Vulkan，表现仍不同

支持 Vulkan 只说明“可以调用这套 API”，不表示所有硬件特性一样。`VulkanDevice` 会查询并暴露许多能力，例如：

- 计算队列数量与 workgroup 限制；
- FP16 storage、FP16 arithmetic、INT8 storage/arithmetic；
- subgroup（类似 GPU 内部向量协作）能力；
- buffer/image 存储格式；
- 驱动已知问题和黑名单。

因此 ncnn 会依据设备能力选择可用 shader 路径和精度。不能仅凭“手机有 Vulkan”就承诺 FP16 一定更快或 INT8 一定可用。实际信息可通过 ncnn 的 GPU 枚举日志、`get_gpu_count()`，以及系统工具（如桌面 Linux 的 `vulkaninfo`）确认。

### 什么时候应考虑 Vulkan

GPU 通常更可能获益于：较大的卷积/矩阵计算、高分辨率特征图、连续视频流、多个可连续执行的 GPU Layer，或输入本来就由 GPU 图像管线产生的场景。

CPU 往往更合适于：小型分类模型、单次偶发请求、算子频繁回退 CPU、预处理/后处理都在 CPU，或目标设备 Vulkan 驱动不稳定的场景。

端到端延迟可粗略理解为：

```text
GPU 总耗时 = 上传 + GPU 排队/启动 + 所有 GPU 算子 + 下载 + 必要同步
CPU 总耗时 = 所有 CPU 算子 + CPU 侧预处理/后处理
```

只有当 GPU 节省的计算时间大于额外传输和调度成本时，GPU 才会更快。故“GPU 利用率低”或“打开 Vulkan 更慢”并不一定是 bug。

### 在 ncnn 中启用：构建与运行是两步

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

#### 上面每一行分别是什么意思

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

### 一次普通 GPU 推理发生了什么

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

#### 串联代码里的附加对象是什么

| 名称 | 解释 |
| --- | --- |
| `const ncnn::VulkanDevice* vkdev` | 指向已选择 GPU 的只读指针。`const` 表示这段代码不应修改设备对象，`*` 表示变量保存的是地址而非整份设备副本。 |
| `VkCompute cmd(vkdev)` | 一个“命令记录本”。构造它不等于 GPU 已开始计算；后面的操作只是写入待执行任务。 |
| `VkMat feature_gpu` | 一个将位于 GPU buffer 中的中间特征图。其数据不在普通 CPU 内存里，不能直接用 `float*` 读取。 |
| `extract(..., feature_gpu, cmd)` | 让第一个网络把输出记录为 GPU 张量，并把所需计算追加到 `cmd`。 |
| `input(..., feature_gpu)` | 将该 GPU 张量作为第二个网络的输入，避免先下载到 CPU 再上传。 |
| `submit_and_wait()` | 把命令本交给 GPU 并等待完成。等待后才能安全读取依赖这些命令的 CPU 结果或回收资源。 |

如果第一个网络结束后立刻只需要 CPU `Mat`，可以使用普通 `extract`；`VkMat` 串联主要用于“后面仍有 GPU 工作”的情况。

### Layer 不支持 Vulkan 时会怎样

ncnn 的 GPU 调度可以对不支持 Vulkan 的 Layer 自动走 CPU fallback：需要先把它的输入从 GPU 下载到 CPU，执行 CPU Layer；下一个 GPU Layer 再上传。它保证了模型可运行，但跨边界非常昂贵。

因此评估一个模型前，除了看“能否打开 Vulkan”，还应问：

1. 热点卷积、矩阵乘等 Layer 是否有 GPU 实现？
2. 一次推理中出现几次 CPU↔GPU 边界？
3. 输入和最终输出是否必须回到 CPU？
4. 该设备是否支持期望的 FP16/INT8 路径？

官方 Layer 支持情况和常见故障见 `docs/how-to-use-and-FAQ/FAQ-ncnn-vulkan.md`。

### 上手与排障清单

1. 先让同一模型在 CPU FP32 得到固定正确输出。
2. 确认 Release 库在构建时启用了 `NCNN_VULKAN`。
3. 在目标设备确认驱动、GPU 枚举和设备选择。
4. 只开启 Vulkan，对比输出误差和端到端延迟。
5. 再尝试 FP16、`VkMat` 串联或自定义 allocator；每次只改变一个变量。
6. 出现随机卡顿、pipeline 创建失败或崩溃，优先升级驱动并开启 validation layer。

读完本章，读者应能用自己的话说明：Vulkan 是跨厂商的低开销 GPU API；ncnn 把神经网络算子实现为 compute shader；它的关键成本不只是算子本身，还包括内存位置、命令提交与同步。

### 三个常见误解

**“有独立显卡就一定会使用它。”** 不一定。系统驱动、Vulkan 枚举、ncnn 设备选择和模型 Layer 支持都要成立。

**“Vulkan 是显卡渲染，所以不能算神经网络。”** 不对。Vulkan 同时有图形和计算能力；ncnn 使用的是 compute shader，不需要创建窗口或显示画面。

**“只要把输入转为 VkMat 就完成优化。”** 不对。若下一步要立刻回 CPU，上传下载仍然发生。优化的重点是让数据在最合适的位置连续停留，而不是盲目使用更多 GPU 类型。

## 11. 从示例到真实应用

### 示例目录如何读

`examples/` 的文件名大致就是任务类型：

| 示例 | 学习重点 |
| --- | --- |
| `squeezenet.cpp` | 最小分类推理 |
| `mobilenetssd.cpp`、`nanodet.cpp` | 检测与 NMS |
| `yolov8*.cpp`、`yolo11*.cpp` | 新一代 YOLO 的分类、检测、分割、姿态、OBB |
| `ppocrv5.cpp` | OCR 的多模型流水线和字典 |
| `whisper.cpp`、`piper.cpp` | 音频特征、序列输出 |
| `arcface.cpp` | 特征提取和向量相似度 |

示例是可运行的参考，不是通用 SDK。复制前先找出它的四块逻辑：模型加载、预处理、`extract`、后处理；然后只复用与你模型契约一致的部分。

### 以目标检测为例

典型流程如下：

```text
原图
  → 等比例 resize / letterbox（记录缩放和边距）
  → Mat、通道转换、归一化
  → ncnn 推理
  → 解码每个尺度的输出
  → 置信度过滤 + NMS
  → 把框映射回原图
```

最容易出错的是最后两步：不同模型的输出排列、anchor、stride、是否已 sigmoid、NMS 类型均可能不同。应从模型原始实现逐项确认，而非只看文件名同为“YOLO”。

### 工程化建议

- 把模型路径、Blob 名、输入尺寸、均值方差、类别表做成版本化配置。
- 把预处理和后处理写成独立函数，并为固定样本保存 golden output。
- 把同步推理封装在小接口内，再由应用层决定队列、丢帧和线程模型。
- 为模型加载失败、Vulkan 不可用、输出异常提供可观测日志和 CPU fallback 策略。

### 多模型流水线

OCR、人体分析等常先检测再裁剪识别。不要盲目为每个小模型创建 GPU 往返路径；应测量整条管线。若必须串联 GPU 网络，优先复用 `VkMat`；若裁剪/NMS 在 CPU，可能让相关模型都在 CPU 更简单且不慢。

### 怎样把示例改成自己的程序

不要从示例文件顶部一路复制到结尾。更稳的做法是先画出自己的函数边界：

```text
load_model()     只做一次：路径、Net、标签表、GPU 选择
preprocess()     每个输入：图像转 Mat、缩放、归一化
infer()          每个输入：创建 Extractor、input、extract
postprocess()    每个输出：解码、阈值、NMS、坐标映射
```

随后从示例中只取对应函数的逻辑。这样模型升级、换任务或接入摄像头时，不会把 UI、文件读取和推理细节缠在同一个几百行函数中。示例中硬编码的类别数、输入尺寸、Blob 名尤其要改成自己的模型配置。

### 用“黄金样本”保护应用

选 3 到 10 个具有代表性的输入，保存预期类别/框/文字或关键数值。每次换模型、改预处理、升级 ncnn 或切换 CPU/GPU 都跑一遍。这种小型回归集比“看起来识别一张图没问题”可靠得多。

## 12. 自定义层与扩展

### 何时需要自定义层

先尝试通过 pnnx 的图转换、现有算子组合或在应用侧完成后处理。只有当算子确实无法表示、性能热点明确，或希望模型图自包含时，才考虑自定义 Layer。这样维护成本更低。

### 一个 Layer 的生命周期

1. 继承 `ncnn::Layer`，声明参数和权重成员。
2. 在 `load_param(const ParamDict&)` 读取 `.param` 的 key。
3. 在 `load_model(const ModelBin&)` 读取 `.bin` 权重。
4. 根据输入输出个数和是否原地修改，实现合适的 `forward` / `forward_inplace`。
5. 用 `DEFINE_LAYER_CREATOR` 提供创建函数，并通过 `register_custom_layer` 注册。

```cpp
class ScaleLayer : public ncnn::Layer {
public:
    ScaleLayer() { one_blob_only = true; support_inplace = true; }
    int load_param(const ncnn::ParamDict& pd) override {
        scale = pd.get(0, 1.f);
        return 0;
    }
    int forward_inplace(ncnn::Mat& blob, const ncnn::Option&) const override;
private:
    float scale;
};
```

上例只展示结构；真实实现还要处理 `elempack`、数据类型、线程数、错误返回及空张量。

### 如何选择 forward 接口

| 场景 | 主要接口 |
| --- | --- |
| 单输入、单输出、非原地 | `forward(const Mat&, Mat&, ...)` |
| 单输入、可原地 | `forward_inplace(Mat&, ...)` |
| 多输入或多输出 | `forward(vector<Mat>&, vector<Mat>&, ...)` |

声明 `support_inplace=true` 不代表任何时候都会原地执行：当输入仍被别的消费者使用时，运行时必须保留原值。必须保证原地计算的数学语义正确。

### CPU、优化和 Vulkan 的推进顺序

先写朴素、正确的 CPU FP32 版本；接着加入测试，再优化 packing/SIMD；最后才增加 Vulkan shader、上传权重、创建/销毁 pipeline 和记录 command。每一层均需有 CPU fallback 和数值对照。

仓库中的官方逐步教程为 `docs/developer-guide/how-to-implement-custom-layer-step-by-step.md`；全局内置算子可以从 `src/layer/` 找到通用实现，再对照 `src/layer/arm`、`x86`、`riscv`、`vulkan` 的专用实现。

### 不写自定义 Layer 的替代方案

自定义 Layer 会进入模型格式、转换器、C++、测试和可能的 GPU shader，维护成本高。先判断需求是否其实属于以下情况：

- 只是最终结果筛选或画框：放在应用后处理。
- 只是两个已有算子的组合：让 pnnx 保留/融合为现有图。
- 只是固定常量变换：尝试在转换阶段折叠进权重。
- 训练模型用了不兼容算子：优先改训练/导出模型为等价的标准算子。

只有当这一操作必须留在网络中、数据量大到应用侧处理成为热点，或确实没有等价算子时，自定义 Layer 才值得。这样做出来的扩展更小，也更容易测试。

### 一个 Layer 的验收问题

写完后请逐项回答：输入 shape 错时是否返回错误而不是越界？pack1 与 pack4 是否一致？没有权重/有权重是否都正确？FP32 参考结果是什么？多线程是否写到了同一块输出？若有 Vulkan，CPU fallback 是否仍可运行？这些问题比“能跑通一张 demo 图”更接近框架开发。

## 13. 源码导读

### 推荐阅读顺序

```text
src/net.h / net.cpp
  → src/layer.h / layer.cpp
  → src/mat.h / mat.cpp
  → src/option.h、allocator.h
  → src/layer/<通用算子>
  → src/layer/<arm|x86|riscv|vulkan>/<优化实现>
```

先理解控制流，再读计算内核。直接阅读大量 NEON、AVX 或 GLSL 会丢失框架如何加载、调度和释放数据的全貌。

### 关键目录地图

| 路径 | 内容 |
| --- | --- |
| `src/` | 运行时、网络、张量、内存、CPU/GPU 基础设施 |
| `src/layer/` | 通用 Layer 实现和平台特化目录 |
| `src/layer/shader/` | Vulkan compute shader 源码 |
| `tools/` | 模型转换、优化、量化、资源嵌入工具 |
| `examples/` | 端到端任务参考 |
| `benchmark/` | 性能测量工具与设备排行资料 |
| `tests/` | 单元、模型和性能测试 |
| `toolchains/` | 多平台交叉编译配置 |
| `python/` | Python 绑定相关代码 |

### 一次 CPU 推理的简化过程

1. `Net` 解析 param，按 Layer 类型创建对象，随后让各层读取权重。
2. `Extractor::input` 把输入 `Mat` 放到指定 Blob。
3. `extract` 找到目标 Blob，递归/按依赖顺序计算前置 Layer。
4. Layer 从 allocator 申请输出和 workspace，执行 `forward`。
5. 最后消费者用完的 Blob 可在 lightmode 中回收。

真实实现还包含多输入输出、in-place、动态 shape、Vulkan、错误处理和缓存，但上述主线是理解源码的锚点。

### 多架构优化的组织方式

通用 Layer 定义正确语义；平台目录添加更快实现。CMake 根据目标架构编译相应代码，运行时 CPU 特征检测选择可用指令集路径。这种“通用正确性 + 可选专用内核”是 ncnn 可跨多种设备的关键。

想贡献代码时，先读 `CONTRIBUTING.md`，再为修改补充 `tests/`；优化不能只在自己的单一设备上正确或更快。

### 带着问题读源码

第一次读源码最容易犯的错是从 `src/` 第一行读到最后一行。更有效的方式是选一个问题追踪：

| 你想知道什么 | 首先打开 |
| --- | --- |
| `extract` 为什么能得到输出 | `src/net.cpp` 的 `Extractor::extract` |
| 输入 Mat 何时被释放 | `NetPrivate::do_forward_layer` |
| `w/h/c` 和对齐如何计算 | `src/mat.h`、`src/mat.cpp` |
| 内存池为何能复用 | `src/allocator.cpp` |
| 一个卷积如何从参数走到计算 | `src/layer/convolution.cpp` |
| GPU Layer 如何调 shader | `src/layer/vulkan/` 与 `src/layer/shader/` |

每次只跟一条数据或一个参数：它在哪里创建、被谁读取、何时释放。读懂一条完整链路后，再横向比较 ARM/x86/Vulkan 版本，比收集零散类名有效得多。

## 14. 排障清单

### 结果错误：按这个顺序排查

1. 模型和 param/bin 是否来自同一次转换，文件路径是否正确。
2. 输入 Blob 名、输出 Blob 名、输入 shape 和 dtype 是否正确。
3. RGB/BGR、resize/letterbox、mean/norm、旋转方向是否复刻训练。
4. 用 CPU FP32 关闭 Vulkan、FP16、INT8 和多线程，建立基线。
5. 用固定输入与原框架逐层比对，寻找第一个偏差层。
6. 检查后处理：softmax/sigmoid、anchor、NMS、坐标回映射。

`docs/how-to-use-and-FAQ/FAQ-ncnn-produce-wrong-result.md` 收集了颜色顺序、非连续 OpenCV ROI、通道对齐、Extractor 缓存和 FP16 溢出等高频原因。

### 性能不如预期

- 确认运行的是 Release，而非 Debug。
- 测端到端时间，不只测 `extract`；相机拷贝、resize、NMS 也可能是热点。
- 改变线程数并观察热/降频状态；避免与 UI、解码器过度抢核。
- GPU 路径检查是否有频繁 upload/download，以及模型是否真正支持 Vulkan。
- 检查是否每帧重复加载模型、创建昂贵资源或读取磁盘。

### 内存持续增长或偶发崩溃

- 确保每帧创建/销毁状态正确的 Extractor，避免无限保存输出 `Mat`。
- 限制并发请求数；每个并发 Extractor 都会拥有自己的激活内存。
- 审核自定义 allocator、Vulkan allocator 的 acquire/reclaim 配对与 GPU 同步。
- 用 ASan 复现 CPU 越界；GPU 问题开启 validation layer 并缩小到最小模型。

### 一个实用的最小复现模板

保存：模型版本、固定输入文件、预处理参数、目标设备/驱动、构建开关、完整日志、期望与实际输出。把问题缩小成一次 `load → input → extract`，比从整套 App 或摄像头流水线排查更高效。

### 先分清“正确性问题”还是“环境问题”

同一个输入在 PyTorch 和 ncnn CPU FP32 都不同，通常是模型、预处理或后处理问题；CPU FP32 正确但 Vulkan 不正确，才优先看 GPU 后端和精度；同一二进制在 A 设备正确、B 设备失败，则优先看驱动、指令集、内存和资源路径。

这种二分法能避免一次同时改十个开关。每次只减少一个变量：固定模型、固定输入、固定后处理，再改变一个后端或精度选项。排障不是猜答案，而是在不断缩小“可能出错的层”。

### 日志应包含哪些事实

一条有用日志至少包括模型版本、输入 shape、输入/输出 Blob 名、返回码、线程数、是否 Vulkan、GPU 名/驱动、精度选项和耗时。不要记录完整用户图像或敏感特征；既要能复现，也要注意数据安全。

## 15. 术语表与官方资料

### 术语表

| 术语 | 通俗解释 |
| --- | --- |
| Layer | 一步计算，如卷积、ReLU、reshape |
| Blob | 在 Layer 之间传递的张量 |
| `Mat` | ncnn 的 CPU 张量容器 |
| `VkMat` | 位于 Vulkan buffer 的张量 |
| Extractor | 一次推理的有状态执行上下文 |
| packing | 将多个标量放入一个逻辑元素以匹配 SIMD |
| allocator | 管理张量内存申请和复用的对象 |
| lightmode | 及时释放不再需要的中间 Blob 的策略 |
| calibration | 用代表性数据估计量化 scale 的过程 |
| pipeline | Vulkan 中预先创建的 shader/资源执行配置 |

### 本仓库的权威资料入口

- `README.md`：项目定位、快速开始和 API 片段。
- `docs/how-to-build/how-to-build.md`：各平台构建指南。
- `docs/how-to-use-and-FAQ/`：模型加载、PyTorch/ONNX、INT8、Vulkan、FAQ。
- `docs/developer-guide/`：模型格式、packing、内存、算子、扩展和贡献指南。
- `docs/benchmark/` 与 `benchmark/README.md`：基准测试和设备数据。
- `examples/`：真实任务的参考实现。

### 在线官方资料

- ncnn GitHub：<https://github.com/Tencent/ncnn>
- pnnx GitHub：<https://github.com/pnnx/pnnx>
- ncnn Wiki：<https://github.com/Tencent/ncnn/wiki>

在线内容会随版本演进；实际部署应优先以当前 checkout 的源码、`CMakeLists.txt` 和内置 `docs/` 为准。遇到模型转换问题，也请核对 pnnx 的当前算子支持表。

### 下一步

建议选一个 `examples/` 中最接近业务的模型，先完成固定样本的 CPU FP32 对齐；随后加入真实预处理和后处理；最后才进入多线程、Vulkan 和量化优化。这条路线最稳，也最容易积累可复用的部署经验。

### 官方资料该怎样使用

README 适合找快速开始和当前能力边界；`docs/how-to-build/` 适合遇到平台/交叉编译问题；`docs/how-to-use-and-FAQ/` 适合查部署现象；`docs/developer-guide/` 面向改框架和算子；示例则用于理解一类任务的端到端数据流。

当网上博客与当前源码冲突时，以当前 checkout 的 `CMakeLists.txt`、头文件和内置文档为准。ncnn 持续演进，旧博客的参数名、支持范围或转换流程可能已经过时。本书中的源码路径就是帮助你回到一手事实的入口。

## 16. 构建系统与代码生成

这一章回答一个经常被忽略的问题：**`#include "net.h"` 之后，编译器到底把哪些实现放进了库？** 理解它能解释“为什么某个 Layer 不存在”“为什么 Vulkan 没生效”“为什么同一份源码在手机和 PC 上走不同指令”。

### 总入口：根目录 `CMakeLists.txt`

根 CMake 文件负责三件事：识别目标平台，声明功能开关，再把子目录组合成一个库。可以把它看作 ncnn 的“装配清单”。

```text
CMake 配置
  ├─ 判断 CPU 架构、编译器、系统
  ├─ 打开/关闭 NEON、AVX、RVV、Vulkan、INT8 等能力
  ├─ 配置 glslang 和 shader 编译规则（可选）
  └─ add_subdirectory(src / tools / examples / tests / benchmark)
```

例如根文件中的 `NCNN_VULKAN` 默认关闭；打开它不仅多了一个运行时开关，还会编译 Vulkan 包装层、Layer 的 Vulkan 实现、shader 及其生成的 SPIR-V 数据。`NCNN_INT8`、`NCNN_BF16`、`NCNN_OPENMP` 也不是简单宏，它们会影响可编译代码、模型能力和工具是否存在。

### “通用代码 + 架构专用代码”的编译模型

源码大致分两层：

```text
src/layer/convolution.cpp       通用、保底的卷积语义
src/layer/arm/convolution_arm.* ARM/NEON 优化
src/layer/x86/convolution_x86.* x86/SSE/AVX 优化
src/layer/riscv/...             RISC-V/RVV 优化
src/layer/vulkan/...            GPU 实现
```

构建目标是 ARM 时会纳入 ARM 目录，x86 时纳入 x86 目录。若开启 `NCNN_RUNTIME_CPU`，一个二进制还能在运行时检查 CPU 特征并选择安全的最快路径；这样同一个 Android 包可同时覆盖不同代际芯片。前提是编译器和 CMake 都支持这些指令集开关。

**重要区别：**“源码中有 AVX 文件”不等于你的库一定包含 AVX；“库包含 AVX”也不等于当前 CPU 一定会执行 AVX。前者由构建决定，后者由运行时特征检测决定。

### `src/CMakeLists.txt` 的生成步骤

`src/CMakeLists.txt` 不只列出 `.cpp` 文件，还会从模板生成几份头文件：

| 生成物 | 用途 |
| --- | --- |
| `layer_declaration.h` | 内置 Layer 的创建函数声明 |
| `layer_registry.h` | Layer 类型到创建函数的注册表 |
| `layer_shader_registry.h` | shader 类型到数据的注册表 |
| `layer_shader_spv_data.h` | 编译后的 SPIR-V 字节数据 |
| `layer_type_enum.h` | Layer 类型枚举 |

这些生成物位于 **build 目录**，不是手工维护的源文件。新增内置 Layer 时，如果只写了 `.cpp` 却没有把它放进 CMake 维护的 Layer 列表，常见结果就是：源码能局部编译，但 `.param` 中的类型名无法创建 Layer。

### Vulkan shader 为什么能“编进库”

Vulkan Layer 的 shader 以 `.comp` 源码存在于 `src/layer/shader/`。构建时会执行 shader 编译和字节转换，生成 SPIR-V，再由 `ncnn-generate-spirv` 目标确保库依赖这些生成物。这样部署时不必携带一堆 `.comp` 文本文件，运行时可直接创建 compute pipeline。

这也是为什么修改 shader 后应重新配置/构建，而不能只替换 C++ 动态库的一小部分。

### 最小库与功能裁剪

`docs/how-to-use-and-FAQ/build-minimal-library.md` 讲述了按 Layer 裁剪库的官方方法。裁剪的收益是包体和攻击面更小，代价是模型一升级可能出现“layer type not exists”。可靠做法是：

1. 从目标 `.param` 统计所有 Layer 类型。
2. 保留其依赖的通用和平台实现。
3. 在目标设备加载真实模型做冒烟测试。
4. 将该模型清单纳入 CI，避免裁剪配置悄悄失效。

本章的阅读成果应是：你知道某项能力在配置阶段被决定，而不是盲目在运行时调一个 `opt` 字段。

### 一次构建实际经历了什么

第一次执行 CMake 时，它会探测编译器、系统头文件、目标架构和可选依赖，再把你的选项写入 build 目录缓存；随后生成 Ninja、Visual Studio 或 Makefile 工程；最后这些工程调用编译器，把几十/几百个源文件编译并链接成 ncnn 库。

```text
源码 .cpp/.h/.comp
  → CMake 配置（选择文件和宏）
  → 编译器（生成 .obj/.o）
  → 链接器（生成 ncnn 库）
  → install（复制头文件、库、CMake package）
```

所以改了 `NCNN_VULKAN`、目标架构或编译器后，最稳妥的做法是使用新的 build 目录重新配置。只执行一次增量编译有时会继续使用旧缓存，造成“命令写了 ON，实际库却没变化”的错觉。

### 宏与运行时开关的区别

`#if NCNN_VULKAN` 这类编译期宏决定一段代码是否存在于二进制中；`net.opt.use_vulkan_compute` 则是在已有 Vulkan 代码的前提下决定本次 Net 是否使用它。前者像“工厂有没有装 GPU 生产线”，后者像“今天这批产品要不要走那条线”。两者缺一不可。

## 17. 模型加载与图构建

`Net` 的职责不是“把两个文件读进内存”这么简单。它把线性的 `.param` 文本转换成可执行图：每个 Blob 知道生产者，每个 Layer 知道输入和输出，之后 `Extractor` 才能按输出反向找到依赖。

### 从 API 到源码入口

应用通常调用：

```cpp
ncnn::Net net;
net.load_param("model.param");
net.load_model("model.bin");
```

对应入口在 `src/net.cpp` 的 `Net::load_param` 和 `Net::load_model`。同一类 API 还有内存、`FILE*`、Android Asset 和二进制 param 版本；选择正确接口很重要。例如一段普通文本缓冲区应使用 `load_param_mem`，不是把它误当成文件路径。

### `load_param` 做了什么

可用下面的伪代码理解其核心工作：

```text
读 magic、层数、Blob 数
为每一层：
  读 Layer 类型、名字、bottom/top 数量和参数
  通过内置/自定义 registry 创建 Layer 对象
  记录该 Layer 的 bottoms、tops
  为新 Blob 分配索引，记录 producer 和 consumer
  调 Layer::load_param(ParamDict)
根据图信息标记输入、输出，并准备 pipeline / shape 相关信息
```

这里的关键数据结构是 `NetPrivate` 持有的 `layers` 与 `blobs`。`Layer` 中的 `bottoms`、`tops` 保存的是 **Blob 索引**，不是字符串；字符串只用于加载和 API 查找。执行阶段用整数索引访问 vector，避免重复哈希/字符串比较。

### Blob 的 producer / consumer 为什么重要

考虑图：

```text
input → conv ─┬→ relu → out1
              └→ skip ─────→ add → out2
```

`conv` 的输出被两条边消费。图结构让运行时知道怎样从 producer 重建它；在 `lightmode` 中，ncnn 倾向于在当前 Layer 用完输入槽后就释放，而不是静态地长期保存到最后一个消费者。若 `skip` 后来仍需要 `conv`，执行器会递归重算它。这是以少量重复计算交换更低激活内存的设计，也解释了为什么图结构会影响内存峰值。

`load_param` 还检查/维护生产者消费者关系，因此修改 param 文件的 Blob 名或输入输出数时，问题不只是“名字错了”，而可能破坏整个图的连通性。

### `load_model`：权重由 Layer 自己解释

`.bin` 是一条按 Layer 顺序读取的字节流，但 `Net` 不需要理解每一种权重形状。它依次调用各个 Layer 的 `load_model(const ModelBin&)`。例如 `src/layer/convolution.cpp`：

1. 依据 `weight_data_size` 读卷积核；
2. 若 `bias_term` 为真，再读 bias；
3. 若为 INT8，再读 scale；
4. 某些情况把加载的 FP32 权重转为运行时需要的格式。

这是一种清晰的分工：Net 管理“按什么顺序”，Layer 管理“这一段 bytes 的语义”。因此 param 和 bin 必须成对匹配；用 A 的 param 配 B 的 bin，即使没有立即崩溃，权重偏移也会从第一处不一致开始错位。

### 图构建之后的资源准备

启用 Vulkan 时，加载阶段还可能创建 GPU 版本的 Layer、上传权重、创建 pipeline；这些操作依赖 `Net::opt`。所以应在 `load_param/load_model` **之前**设置 Vulkan 设备和影响后端的 Option。之后再改开关，模型中已有的资源不会自动重建。

### 阅读建议

先对着一个很短的 `.param` 文件在 `Net::load_param` 打断点，观察 `layers` 与 `blobs` 增长；再进入一个 `Convolution::load_param/load_model`。这一趟能把“模型格式”和“面向对象 Layer”连接起来。

### 两种错误发生在不同加载阶段

`load_param` 失败通常意味着图读不出来：magic 不匹配、Layer 类型不存在、Blob 名/数量不合法、参数格式错误。`load_model` 失败通常意味着权重读不出来：bin 文件丢失、文件截断、param/bin 不配对、内存不足或该精度未编入库。

把这两步分开检查很实用：先只调用 `load_param`，确认网络图可以被创建；再调用 `load_model`，确认权重流可按顺序读取。日志中记录两个返回码，远比把它们合成一句“模型加载失败”有诊断价值。

### 为什么输入/输出名字有时找不到

Layer 名和 Blob 名不是同一个东西。Layer 是“操作机器”的名字，Blob 是“数据线”的名字；`ex.input()` / `ex.extract()` 要的通常是 Blob 名。pnnx 转换后常出现 `in0`、`out0`，旧模型可能是 `data`、`prob`。不要根据层名猜输入输出，应查看 param 或使用 `Net::input_names()`、`output_names()`（在启用字符串支持时）确认。

## 18. Extractor：按需执行网络

很多初学者把 `Extractor` 当成 `Net::run()` 的别名。源码中的设计更精细：**Net 是已加载、基本只读的程序；Extractor 是这次运行的工作区和执行器。**

### Extractor 私有状态

`src/net.cpp` 中的 `ExtractorPrivate` 至少保存：

```text
const Net* net                 指向共享模型
vector<Mat> blob_mats          本次 CPU Blob 槽位
Option opt                     从 Net 拷贝的本次运行选项
vector<VkMat> blob_mats_gpu    本次 GPU Blob 槽位（启用 Vulkan 时）
```

`Net::create_extractor()` 会按 Blob 总数创建这些槽位。槽位起初 `dims == 0`，表示“本次尚未有值”。`input()` 只是把输入 Mat 放进指定槽位；它不会立即跑完整个网络。

### `extract()` 的按需计算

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

### `do_forward_layer`：接口适配器

Layer 有四种 CPU forward 形态：单输入/多输入，原地/非原地。`do_forward_layer` 的工作是根据 Layer 的能力标志选择正确调用：

| Layer 属性 | 常见调用 |
| --- | --- |
| 单输入、非原地 | `forward(const Mat&, Mat&, opt)` |
| 单输入、可原地 | 优先 `forward_inplace(Mat&, opt)` |
| 多输入、多输出 | vector 版本的 `forward` |
| 多输入、可原地 | vector 版本的 `forward_inplace` |

当一个“理论上可原地”的输入被应用外部持有或数据引用并不独占时，不能破坏原值。lightmode 下源码会检查引用计数并在必要时 clone；对图分支，执行器更倾向于释放输入槽，未来需要时从 producer 重算。这个细节是 Graph 框架中“原地优化安全性”的核心。

### batch 的处理方式

ncnn 的传统接口更偏单样本。源码会针对具有 `n` 的 Mat 做批处理适配：把批次拆开计算或走 Layer 支持的路径，再合并输出。不要假设每个 Layer、每种 packing、每个 Vulkan 路径对任意 batch 都有相同收益；需要用目标模型测试。

### 为什么每帧新建 Extractor

同一个 Extractor 会缓存 `blob_mats`。若你只替换输入却复用旧执行状态，某些中间 Blob 仍被视作“已计算”，结果自然可能来自上一帧。新建 Extractor 的成本通常远低于一次网络推理，换来的却是清晰的请求隔离。

并发时可安全的基本模式是“共享加载好的 Net，线程/任务各自创建 Extractor”。若再共享自定义 allocator 或 GPU 资源，需确认其线程安全和生命周期。

### 用一个分支图走一遍

设 `conv` 同时给 `relu` 和 `skip` 使用，而最终需要 `add`：调用 `extract(add)` 时，执行器先发现 add 缺输入，于是分别计算 relu 与 skip；relu 缺输入时又计算 conv。等轮到 skip，若 conv 的结果仍在槽位中就直接使用；若 lightmode 已释放，执行器会按 producer 链重新计算 conv。

这就是“按需执行”的直观含义：Extractor 不是维护一份永久完整的网络快照，而是在当前请求中按目标把必要数据准备出来。它用内存、重复计算和缓存之间的选择，换取适合移动设备的可控行为。

### 为什么 `extract` 可以多次调用

同一个 Extractor 对同一输入可提取多个输出或中间 Blob。没有 lightmode 或数据尚在时，已有结果可直接复用；开启 lightmode 后，某些路径可能重算。调试时为了让现象稳定，可先关闭 lightmode、只用 CPU FP32，并固定提取顺序；确认正确后再恢复优化选项。

## 19. Mat：张量布局、引用计数与 packing

`Mat` 是 ncnn 最重要的数据结构。它既是输入输出容器，也是每层传递特征图的方式。要读懂算子、内存与性能，必须先正确理解它；把它当作“普通连续 float 数组”会造成大量误判。

### 一个 Mat 里有哪些信息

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

### 为什么有 `cstep`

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

### 浅拷贝、clone 与生命周期

```cpp
ncnn::Mat a = ...;
ncnn::Mat b = a;         // 共享同一数据，引用计数增加
ncnn::Mat c = a.clone(); // 分配新内存并复制
```

这种引用计数让 Layer 传递 Blob 很便宜，也是图分支可以共享输入的基础。代价是：若原地修改共享 Mat，会改到其他使用者。因此运行时不会只因 Layer 声明 `support_inplace` 就盲目覆盖；还要看数据是否独占、是否还有消费者。

外部内存构造的 Mat 更需谨慎：Mat 是否拥有内存、外部缓冲何时失效、线程是否继续使用，都由构造方式与 allocator 决定。不要把临时 `std::vector` 的 `data()` 包成 Mat 后让 vector 立即析构。

### packing：让张量贴合 SIMD

`elempack` 表示一个逻辑元素装进多少个相同标量。例如 40 个 FP32 数：

```text
pack1: w = 40, elemsize = 4,  elempack = 1
pack4: w = 10, elemsize = 16, elempack = 4
```

pack4 并没有减少真实标量数；它改变了观察方式和内存排列，使一个 NEON/SSE 向量加载刚好得到 4 个 float。3D Mat 通常沿 `c` 轴 packing，2D Mat 通常沿 `h`，1D Mat 沿 `w`。当维度不能整除时，可能需要补零或退回 pack1。

`ncnn::convert_packing` 是显式转换工具。它有成本，因此性能设计要让相邻 Layer 尽可能在相同 packing 下连续运行；不断 `pack1 → pack4 → pack1` 可能比朴素计算还慢。

### CPU 与 GPU Mat

`VkMat` 与 `VkImageMat` 复用大部分 shape/packing 概念，但数据由 `VkAllocator` 管理，不能直接用 CPU 指针读取。需要通过 Vulkan command 上传/下载或统一内存映射接口。它们是“同一种逻辑张量在不同存储位置的表示”，而不是可以随意强制转换的 C++ 类型。

### 阅读练习

打开 `src/mat.cpp` 的 `Mat::create(w,h,c,elemsize,elempack,allocator)`，计算一个 `w=2,h=3,c=4,pack4` 的 shape；再对照 `docs/developer-guide/element-packing.md` 的内存示意。理解这一点后再读 SIMD 卷积会轻松很多。

### 一个 shape 例子

假设模型输出 80 个类别分数，FP32、pack1 时可视为 `w=80, elemsize=4, elempack=1`。若某个优化路径使用 pack4，同样 80 个标量可能表示为 `w=20, elemsize=16, elempack=4`。因此仅看到 `w=20` 不能断言输出只有 20 个数；真实标量数还要乘 `elempack`。

这也是读取输出时常见的错误来源。业务后处理通常希望普通 pack1 数组，可先确认/转换布局再解析；而框架内部应尽量保持 packed 状态，让相邻算子利用向量化，不要无意义地来回拆包。

### 空 Mat 与错误处理

`dims == 0` 常被 ncnn 用作“尚无数据”或“分配/计算失败后的空对象”信号。Layer 分配输出后应检查 `empty()`，并返回非 0 错码；调用者也应在 `extract` 失败时停止读取输出。把空 Mat 当成 shape 为零的正常结果继续解引用，会变成难定位的崩溃。

## 20. Allocator：内存复用与 lightmode

推理速度不只取决于乘加次数。移动端每帧反复申请、释放大块激活内存会引入锁竞争、碎片和不稳定延迟。ncnn 用 allocator 和执行期生命周期管理来解决这个问题。

### 三类内存，三种用途

从 `Option` 可看到常见的 allocator 槽位：

| allocator | 存什么 | 生命周期特点 |
| --- | --- | --- |
| `blob_allocator` | Layer 输出、会成为图中 Blob 的数据 | 可能被后继 Layer 使用较久 |
| `workspace_allocator` | 算法临时缓冲，如 im2col | 通常只在一个 Layer 内短暂存在 |
| Vulkan blob/workspace/staging | GPU buffer、临时资源、传输缓冲 | 还受 GPU 命令完成时间约束 |

将 workspace 和 blob 混用会降低复用效果，也使峰值难以解释。

### PoolAllocator 的工作方式

`src/allocator.cpp` 中 `PoolAllocator` 维护两张链表：

```text
budgets：空闲、可复用的内存块
payouts：正在被 Mat 使用的内存块
```

`fastMalloc(size)` 先在 budgets 寻找“足够大且不浪费太多”的块；找到后移到 payouts。`fastFree(ptr)` 不立刻归还操作系统，而是从 payouts 移回 budgets。`size_compare_ratio` 控制可接受的尺寸差，`size_drop_threshold` 防止缓存块无限增长。

`PoolAllocator` 对 budgets 和 payouts 加锁，适合需要内部线程安全的复用情形；`UnlockedPoolAllocator` 去掉锁，开销更小，但调用者必须确保不会并发访问同一 allocator。两者都不应在仍有 Mat 指向其内存时析构；源码会把这种情况当成严重错误报告。

### lightmode 到底释放什么

`Extractor::set_light_mode(true)` 只改变本次 Extractor 的 `Option`。在 `NetPrivate::do_forward_layer` 里，Layer 完成后会对本次用作 bottom 的 Blob 槽调用 `release()`，让引用计数下降并归还 allocator。它不是预先做“最后消费者”静态分析，而是依赖按需递归执行：将来确实又需要这个 Blob 时，再由其 producer 重新计算。

用图理解它：

```text
A → B → C
```

执行 B 后，A 的输出槽可释放；执行 C 后，B 的输出槽也可释放。若有分支后续再次请求 A，运行时会重走 A 的 producer 链。lightmode 不会释放你已经赋给应用变量的输出，因为该 Mat 的引用计数仍然存在。

### 内存峰值为何会高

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

### 实战规则

1. 先用默认 allocator 获得正确性和峰值基线。
2. 稳态视频/批量任务再考虑池复用。
3. 自定义池的生命周期必须覆盖所有使用它的 Mat/Extractor。
4. 发生偶发崩溃时，先撤掉自定义 allocator，排除所有权错误。
5. GPU allocator 只有在命令提交完成、资源确实不用后才能 reclaim。

官方自定义 allocator 文档在 `docs/developer-guide/custom-allocator.md`；它应在理解本章后再阅读。

### 为什么“复用”不等于“内存泄漏”

使用 PoolAllocator 时，一次推理结束后释放的块可能仍显示为进程占用，因为它被放回 `budgets` 等待下一帧复用，而非马上还给操作系统。这是性能策略，不必然是泄漏。真正可疑的是：重复执行相同输入后，正在使用的 payouts 或总峰值持续增长，且不会在任务结束后稳定。

区分两者的方法是持续跑固定工作负载，观察预热后是否趋于平台期；同时检查是否把每帧输出、Extractor 或外部 Mat 存进了永不清理的容器。先理解所有权，再调整池阈值。

### workspace 为什么可以更激进

workspace 只服务当前 Layer 的内部算法，例如把局部窗口展开成临时矩阵。Layer 返回后它不应再被任何图边读取，所以可以快速归还池。Blob 则是图中“真正传给下一层的结果”，可能活得更久。这两个概念分开，正是 ncnn 能在不牺牲语义的前提下复用内存的原因。

## 21. Layer 与卷积优化：从语义到 SIMD

Layer 是 ncnn 对“一个算子”的抽象。理解 Layer 的能力标志和卷积实现，是理解框架如何在保持语义的前提下追求性能的关键。

### Layer 基类表达什么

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

### 从普通卷积看 Layer 生命周期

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

### 为什么卷积会有许多算法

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

### 平台专用实现如何接管

ARM/x86/RISC-V 目录的 `Convolution_*` 通常继承或包装通用语义，重写 pipeline/forward，完成权重重排、pack4/pack8/pack16，以及 NEON/AVX/RVV 内核调用。核心技巧有：

- **权重预重排**：让连续加载恰好适合向量寄存器。
- **输出分块**：在 L1/L2 cache 可容纳的范围内计算，减少重复读。
- **向量化**：一次计算多个通道或多个像素。
- **融合**：把 bias、激活等放进同一个内核，减少中间写回。

优化内核并非“更快的 for 循环”而已；它通常要求输入、输出、权重都采用特定 packing。因此 fallback 路径和 packing 转换同样重要。

### 如何读一个优化 Layer

推荐顺序：通用 `convolution.cpp` → 某架构的 `convolution_<arch>.cpp` → 名称含 `pack` 的内核 → 对应 `test_convolution.cpp`。每读一段都问：输入 shape/packing 是什么？权重如何排列？哪个循环被并行/向量化？输出如何与通用版比对？

### 用一个小卷积理解计算量

输入为 224×224、32 通道，输出为 224×224、64 通道，使用 3×3 卷积。每个输出位置、每个输出通道都要看 `3×3×32=288` 个输入与权重对；总乘加量约为 `224×224×64×288`，已经是近十亿级操作。卷积是视觉模型热点并不神秘。

优化的目标不是改变数学式，而是让这些乘加更少等待数据：一次读到多通道（packing/SIMD）、把常用数据留在 cache（分块）、把 bias/激活和卷积一起做（融合）、针对小核减少乘法（Winograd）。每种方式都会改变内存访问或数值路径，因此都需要回归测试。

### 激活融合是什么

许多卷积后立刻接 ReLU、Sigmoid 等激活。若先写完整卷积输出到内存，再读回来执行 ReLU，会多一次写和读；若在卷积计算出一个元素的瞬间调用激活函数，则无需中间特征图。这就是融合。它通常提高速度、降低内存，但会让中间层调试和图转换更需要明确语义。

## 22. Vulkan 后端：命令、资源与混合执行

Vulkan 后端不是“把 C++ for 循环放到显卡上”。它需要显式处理设备、内存、shader、pipeline 和命令提交。ncnn 将这些复杂性集中在 `src/gpu.*`、`src/pipeline.*`、`src/command.*`、`src/simplevk.*` 与 `src/layer/vulkan/`，让应用层仍能使用 `Net` / `Extractor`。

如果还不熟悉 GPU API，请先读第 0 章（见本文“基础概念”部分）的 CPU/GPU/API 部分和第 10 章（见本文“Vulkan GPU 推理”部分）的 Vulkan 入门。本章只解释“这些概念在 ncnn 源码中由谁实现”。

### 关键对象的分工

| 对象 | 可把它理解为 | 主要职责 |
| --- | --- | --- |
| `VulkanDevice` | 一张可用显卡的能力描述与资源工厂 | 队列、特性、allocator 获取/归还 |
| `VkMat` / `VkImageMat` | 位于 GPU 的逻辑张量 | 保存 shape、packing 和 GPU 内存句柄 |
| `VkTransfer` | 数据搬运记录器 | 记录 upload / download / copy |
| `VkCompute` | GPU 指令清单 | 记录 dispatch、barrier，提交并等待 |
| `Pipeline` | 已配置的 shader 程序 | 绑定 SPIR-V、specialization、描述符布局 |
| `VkAllocator` | GPU 内存池 | 分配 buffer/image 和 staging 资源 |

这些对象的名称可在 `src/gpu.h`、`src/command.h`、`src/pipeline.h` 中找到。它们把 Vulkan 的显式资源模型封装起来，但并没有消除其生命周期约束。

### 源码中常见的附加名词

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

### GPU Layer 的生命周期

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

### `Extractor` 的混合执行逻辑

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

### buffer、image 与 packing

`VkMat` 常表示 storage buffer，布局更接近线性张量；`VkImageMat` 用 Vulkan image 表示数据，某些设备/算子可从纹理缓存和图像访问中受益。选择由 Layer 和设备能力决定，应用不要随意强制转换。

GPU 要想快，也同样依赖 packing：向量化的 shader 会按 pack4/pack8 读取。若前后 Layer 需求一致，数据不必重排；否则转换 shader 和额外内存会吞掉收益。

### 命令不是立即执行

`record_upload`、Layer 的 GPU `forward`、`record_download` 是往 `VkCompute` 追加命令。只有 `submit_and_wait()`（或相应提交接口）才真正把它们送往队列并等待完成。这个设计允许多个 Layer、甚至多个网络串成一批 GPU 工作，减少无谓同步。

它也带来常见错误：命令还未完成就回收 allocator、读取下载结果，或把一个仍在使用的 `VkMat` 交给下一个请求。调试时应缩短链路、显式等待、开启 validation layer；正确后再做异步流水线。

### 一张实用的决策表

| 现象 | 优先检查 |
| --- | --- |
| 开了 Vulkan 反而更慢 | 小模型、CPU/GPU 来回、shader 未覆盖热点、驱动/降频 |
| 输出为空或出错 | 构建是否含 Vulkan、设备选择、Layer 支持、命令是否提交 |
| 偶发崩溃 | allocator reclaim 时机、命令同步、多线程共享资源 |
| CPU/GPU 结果差异大 | FP16 精度、shader packing、预处理和 fallback 边界 |

读源码时先从 `NetPrivate::forward_layer` 的 GPU 重载看“何时上传下载”，再读一个简单算子如 `src/layer/vulkan/clip_vulkan.cpp`，最后进入卷积 shader。这个顺序能避免一开始陷入 Vulkan API 细节。

### 一次资源生命周期的时间线

```text
CPU 创建/取得 VkAllocator
  → 创建 VkMat，录制 upload 和 compute 命令
  → 提交给 GPU queue
  → GPU 尚在工作：不能读结果、不能回收相关内存
  → submit_and_wait 返回：结果已完成，可下载/复用/回收
```

普通 CPU 代码常是“函数返回就表示计算结束”；Vulkan 则常是“函数返回只表示命令写好了”。把这个差异记牢，就能理解为何 GPU bug 经常表现为偶发、随机或只在快设备上出现。

### 为什么 shader 有很多变体

同一卷积在 pack1/pack4、FP32/FP16、buffer/image、不同 local memory 能力下，最优线程划分不同。ncnn 预备多个 shader 或 specialization，让 `create_pipeline` 根据设备和 shape 选一条。变体多是为了适配硬件，不是同一算子有多种数学答案；它们都必须与 CPU 基准结果在容差内一致。

## 23. 调试、测试与贡献

推理框架的改动很容易出现“功能看似可用，但某个 shape、某种精度、某个 CPU 才出错”的问题。ncnn 的 `tests/`、`benchmark/` 和诊断开关是理解与改造源码的最后一环。

### 建立三层验证

```text
第 1 层：算子正确性
  同一 Layer 的输入输出与参考实现比较
第 2 层：模型正确性
  固定样本下与 PyTorch/ONNX/旧版本 ncnn 比较
第 3 层：部署性质
  真机上的耗时、峰值内存、稳定性、功耗和并发行为
```

只做第 3 层很难定位问题；只做第 1 层又可能漏掉模型转换或图调度错误。修改通用 Layer 时，至少覆盖 pack1 与常见 packing、边界尺寸、无 bias/有 bias、不同线程数及目标精度。

### 如何定位错误的第一层

最终分类错了，不代表最后一层错了。推荐步骤：

1. 固定随机种子和输入文件，保存输入的原始字节。
2. 先令 CPU FP32 单线程跑通，关闭 Vulkan、FP16、INT8。
3. 用 `extract` 依次取中间 Blob，与参考框架对应节点比 shape 和数值。
4. 找到第一个偏差超出容差的 Layer。
5. 仅对该 Layer 构造最小 `Mat` 测试，排查参数、packing 和边界。

`docs/Home.md` 提供了打印 `Mat` 内容的示例；大的特征图不应逐值肉眼阅读，但可打印 dims、min/max、NaN 数、最大误差和若干固定位置。

### 用编译开关辅助定位

| 手段 | 用途 |
| --- | --- |
| `NCNN_BUILD_TESTS=ON` | 构建仓库测试 |
| `NCNN_BENCHMARK=ON` | 输出 Layer 级 benchmark 信息 |
| `NCNN_ASAN=ON` | 排查 CPU 越界、use-after-free 等内存错误 |
| Vulkan validation layer | 排查 GPU 资源、barrier、描述符和同步错误 |
| 关闭 FP16/INT8/Vulkan | 逐步缩小数值误差来源 |

不要把 ASan 下的性能当成发布性能；它的价值是尽早发现内存错误。性能评估要回到 Release、相同温度/电源状态和固定输入集。

### 性能回归的正确测试方式

对性能优化，应同时记录“前后版本的正确性 + 端到端延迟 + 内存”。预热若干轮后记录多次数据，而不是只取最快一次。不同芯片的 cache、核心数和指令集差异很大，声称某个内核“更快”前至少要说明测试 shape、编译器、线程数和设备。

若新增 SIMD 路径，必须保留通用 fallback；若新增 Vulkan 路径，必须在不支持的设备上继续安全运行。优化分支的触发条件是正确性的一部分。

### 贡献前的检查单

- 改动是否与既有 Layer 接口、参数表、命名风格一致？
- 是否更新了需要的 CMake 注册、shader 生成或文档？
- 是否覆盖 CPU、packing、精度和目标架构的合理组合？
- 是否避免把临时调试输出、设备专属假设带进通用代码？
- 是否阅读 `CONTRIBUTING.md` 并运行最相关的测试？

最有价值的提交通常不是最大的一次重构，而是带有清晰问题、正确性证据、可复现 benchmark 和回退路径的一小步改进。

### 容差不是“允许随便错”

浮点计算的加法顺序不同，或 FP16/INT8 路径存在舍入，都可能让最后几位不同。测试中的容差是事先定义可接受的数值边界，例如最大绝对误差或相对误差；它应依据任务和精度选择，而不是为了让失败测试通过而随意放大。

分类分数有微小差别未必影响类别，检测框的微小偏差却可能影响 NMS，生成模型的误差还可能逐 token 放大。因此测试除了比较张量，也要比较最终任务行为。正确性标准应该服务用户结果，而不是只服务一个 `memcmp`。

### 提交优化前的最后一步

把优化开关关闭，确认通用 fallback 仍能编译和运行；再在不支持该指令集/设备能力的环境上思考会发生什么。高性能路径只要漏掉一个边界条件，就可能让其他用户无法加载模型。框架代码的价值在于“快且可用”，两者缺一不可。

---

## 结语

建议先完成固定样本的 CPU FP32 对齐，再接入真实预处理和后处理；最后才进入多线程、Vulkan 与量化优化。这个顺序最稳，也最容易积累可复用的部署经验。

本文对应的持续更新版本与勘误，请访问 [GitHub 仓库](https://github.com/xy200303/ncnn-zh-tutorial)。教程原创文字以 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.zh-Hans) 许可发布；ncnn 及其相关源码、名称和第三方材料遵循各自的许可条款。