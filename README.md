# Pixai-Tagger-ONNX-comfyui-node

集成了自适应图片预览、可折叠高级设置、独立可调长提示词输出框与单一连线导出端口的中文 UI ComfyUI 单节点图像反推工具（节点名称：`Pixai-Tagger-ONNX`）。

## 节点布局（从上到下）

1. **顶部连线插槽**：左侧 `外接图像(可选)`，右侧仅保留单一 `提示词` 导出端口。
2. **自适应图片预览区**：紧贴 `选择/上传图片` 上方，无多余黑框，随节点缩放自动放大/缩小预览图；点击可上传，也支持直接拖拽/粘贴图片。
3. **核心常用控件**：`选择/上传图片`、`打标模型`、`常规标签阈值`、`角色标签阈值`。
4. **可折叠高级设置**：点击节点底部的展开按钮控制写入 `提示词` 的标签类别（常规/角色/版权/画师/元标签/分级）、各阈值、排序、数量上限、去下划线、括号转义、前置/后置/排除词、预处理与设备缓存。
5. **底部长提示词输出框**：默认加长显示更多内容，支持通过右上角 `− / +` 按钮或底部拖动手柄独立调节提示词框长度，并提供一键 `复制提示词`。

## 模型目录

将 `.onnx` 模型文件与配套标签 CSV（`selected_tags.csv`、`tags.csv` 或 `<模型同名>.csv`）放入：

- `ComfyUI/models/onnx/<模型名称>/`（推荐，例如 `ComfyUI/models/onnx/pixai-tagger-v1.0/model_int8.onnx` + `selected_tags.csv`）
- `ComfyUI/models/taggers/`
- `ComfyUI/models/wd14_tagger/`
- `ComfyUI/custom_nodes/ComfyUI-WD14-Tagger/models/`
