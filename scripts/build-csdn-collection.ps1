$ErrorActionPreference = 'Stop'

$repositoryRoot = Split-Path -Parent $PSScriptRoot
$outputDirectory = Join-Path $repositoryRoot 'csdn'
$outputFile = Join-Path $outputDirectory 'ncnn-中文教程合集.md'
$chapters = @(
    'chapters/00-基础概念/00-先修概念与术语.md',
    'chapters/00-基础概念/01-认识-ncnn.md',
    'chapters/01-快速部署/02-构建与集成.md',
    'chapters/01-快速部署/03-模型转换.md',
    'chapters/01-快速部署/04-第一次推理.md',
    'chapters/01-快速部署/05-输入输出与预处理.md',
    'chapters/02-运行与优化/06-模型格式与网络图.md',
    'chapters/02-运行与优化/07-执行线程与内存.md',
    'chapters/02-运行与优化/08-性能优化.md',
    'chapters/02-运行与优化/09-量化与低精度.md',
    'chapters/02-运行与优化/10-Vulkan-GPU.md',
    'chapters/03-实践与扩展/11-示例与应用.md',
    'chapters/03-实践与扩展/12-自定义层.md',
    'chapters/03-实践与扩展/13-源码导读.md',
    'chapters/03-实践与扩展/14-排障清单.md',
    'chapters/03-实践与扩展/15-术语与资料.md',
    'chapters/04-源码核心/16-构建系统与代码生成.md',
    'chapters/04-源码核心/17-模型加载与图构建.md',
    'chapters/04-源码核心/18-Extractor与图调度.md',
    'chapters/04-源码核心/19-Mat与张量布局.md',
    'chapters/04-源码核心/20-Allocator与内存生命周期.md',
    'chapters/04-源码核心/21-Layer与卷积优化.md',
    'chapters/04-源码核心/22-Vulkan后端源码.md',
    'chapters/04-源码核心/23-调试测试与贡献.md'
)

$header = @'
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

'@

$footer = @'

---

## 结语

建议先完成固定样本的 CPU FP32 对齐，再接入真实预处理和后处理；最后才进入多线程、Vulkan 与量化优化。这个顺序最稳，也最容易积累可复用的部署经验。

本文对应的持续更新版本与勘误，请访问 [GitHub 仓库](https://github.com/xy200303/ncnn-zh-tutorial)。教程原创文字以 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.zh-Hans) 许可发布；ncnn 及其相关源码、名称和第三方材料遵循各自的许可条款。
'@

$articleParts = [System.Collections.Generic.List[string]]::new()
$articleParts.Add($header.TrimEnd())

foreach ($chapter in $chapters) {
    $chapterPath = Join-Path $repositoryRoot $chapter
    if (-not (Test-Path $chapterPath)) {
        throw "找不到章节：$chapter"
    }

    $chapterContent = Get-Content -Raw -Encoding utf8 $chapterPath
    $chapterContent = [regex]::Replace($chapterContent, '(?m)^(#{1,5}) ', {
        param($match)
        '#' + $match.Groups[1].Value + ' '
    })
    $chapterContent = $chapterContent -replace '\[第 0 章\]\(\.\./00-基础概念/00-先修概念与术语\.md\)', '第 0 章（见本文“基础概念”部分）'
    $chapterContent = $chapterContent -replace '\[第 10 章\]\(\.\./02-运行与优化/10-Vulkan-GPU\.md\)', '第 10 章（见本文“Vulkan GPU 推理”部分）'
    $articleParts.Add($chapterContent.Trim())
}

$articleParts.Add($footer.Trim())
New-Item -ItemType Directory -Force $outputDirectory | Out-Null
[System.IO.File]::WriteAllText($outputFile, ($articleParts -join "`n`n"), [System.Text.UTF8Encoding]::new($false))
Write-Output "已生成：$outputFile"
