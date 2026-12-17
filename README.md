# Pixai-Tagger-ONNX-comfyui-node

集成了自适应图片预览、可折叠高级设置、独立可调长提示词输出框与单一连线导出端口的中文 UI ComfyUI 单节点图像反推工具（节点名称：`Pixai-Tagger-ONNX`）。

## 节点布局（从上到下）

1. **顶部连线插槽**：左侧 `外接图像(可选)`，右侧仅保留单一 `提示词` 导出端口。
2. **自适应图片预览区**：紧贴 `选择/上传图片` 上方，无多余黑框，随节点缩放自动放大/缩小预览图；点击可上传，也支持直接拖拽/粘贴图片。
3. **核心常用控件**：`选择/上传图片`、`打标模型`、`常规标签阈值`、`角色标签阈值`。
4. **可折叠高级设置**：点击节点底部的展开按钮控制写入 `提示词` 的标签类别（常规/角色/版权/画师/元标签/分级）、各阈值、排序、数量上限、去下划线、括号转义、前置/后置/排除词、预处理与设备缓存。
5. **底部长提示词输出框**：默认加长显示更多内容，支持通过右上角 `− / +` 按钮或底部拖动手柄独立调节提示词框长度，并提供一键 `复制提示词`。

## Windows 安装

1. **放入节点。** 在本仓库点 **Code → Download ZIP**，解压后把节点文件夹重命名为 `Pixai-Tagger-ONNX-comfyui-node`，再放进 ComfyUI 的 `custom_nodes`。打开这个节点文件夹应直接看到 `__init__.py` 和 `requirements.txt`，不要多套一层目录。

2. **安装依赖。** 用 ComfyUI 自己的 Python 环境，不要在系统终端直接运行裸 `pip`。

   **便携版（Portable）：** 在资源管理器打开 `ComfyUI_windows_portable`（能同时看到 `ComfyUI` 和 `python_embeded` 的那一层），在地址栏输入 `cmd` 并回车，再运行：

   ```bat
   .\python_embeded\python.exe -m pip install -r ".\ComfyUI\custom_nodes\Pixai-Tagger-ONNX-comfyui-node\requirements.txt"
   ```

   **桌面版（Desktop）：** 使用桌面版的[内置终端](https://github.com/Comfy-Org/docs/blob/main/basic-concepts/custom-nodes.mdx#2-installing-node-dependencies)。在包含 `custom_nodes` 的 ComfyUI 数据目录下运行：

   ```bat
   pip install -r ".\custom_nodes\Pixai-Tagger-ONNX-comfyui-node\requirements.txt"
   ```

3. **放入模型。** 从 [PixAI Tagger v1.0 的社区 ONNX 转换版](https://huggingface.co/Mexes/pixai-tagger-v1.0-onnx-fp32-fp16-int8/tree/main) 下载 `model_int8.onnx` 和 `selected_tags.csv`，把两个文件放在同一个 `models\onnx\pixai-tagger-v1.0\` 文件夹里。便携版的 `models` 在内层 `ComfyUI` 目录下；桌面版用安装时选定的数据目录。

4. **试跑。** 完全重启 ComfyUI，在画布双击并搜索 `Pixai-Tagger-ONNX`。添加节点，上传一张图片，选中打标模型并点击运行；提示词框出现标签就说明跑通了。搜不到节点先看启动日志；节点能找到但模型列表为空，先检查 `.onnx` 和配套 CSV 的目录。

## 模型目录

将 `.onnx` 模型文件与配套标签 CSV（`selected_tags.csv`、`tags.csv` 或 `<模型同名>.csv`）放入：

- `ComfyUI/models/onnx/<模型名称>/`（推荐，例如 `ComfyUI/models/onnx/pixai-tagger-v1.0/model_int8.onnx` + `selected_tags.csv`）
- `ComfyUI/models/taggers/`
- `ComfyUI/models/wd14_tagger/`
- `ComfyUI/custom_nodes/ComfyUI-WD14-Tagger/models/`
