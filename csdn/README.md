# CSDN 发布资料

[`ncnn-中文教程合集.md`](ncnn-中文教程合集.md) 是一篇完整的 CSDN 长文，包含教程的全部 24 章，可直接在 CSDN 的 Markdown 编辑器中粘贴发布。

## 发布参数

- 标题：`ncnn 中文教程合集：从部署入门到源码核心`
- 分类：人工智能
- 标签：`ncnn`、`C++`、`模型部署`、`深度学习`、`Vulkan`
- 封面：建议使用深色技术风格的自制封面，不使用 ncnn 官方 Logo。

文章开头的 HTML 注释包含上述发布信息，在支持标准 Markdown 的编辑器中不会显示给读者。

## 更新合集

章节内容以 `chapters/` 为唯一来源。修改章节后，在仓库根目录运行以下命令即可重新生成合集：

```powershell
pwsh -File scripts/build-csdn-collection.ps1
```

生成后，请在 CSDN Markdown 编辑器中打开 `ncnn-中文教程合集.md`，复制全文并预览标题、代码块和表格。发布时保留社区教程与许可证说明。
