# 基于trexlabel的ModelTraining数据集训练工具箱

作者：山东体育学院Chendayday-2005

这是一个面向 YOLOv8 训练的数据与训练流程工具集，覆盖三个核心环节：

1. 视频拆帧：把原始视频拆成可标注图片。
2. 数据集处理：把扁平标注数据转成标准 YOLO 训练目录，并可合并多个数据集。
3. 模型训练：交互式选择数据集与预训练权重后启动训练，自动整理关键输出图与摘要。
4. 搭配https://trexlabel.com进行数据标注，经过视频拆帧后的数据依次标注好后导出即可获得扁平数据。

主要脚本：

1. [VideoSplitterTools/split_video_frames.py](VideoSplitterTools/split_video_frames.py)
2. [DatasetTools/prepare_yolo_dataset.py](DatasetTools/prepare_yolo_dataset.py)
3. [DatasetTools/merge_yolo_datasets.py](DatasetTools/merge_yolo_datasets.py)
4. [ModelTraining/train_yolov8.py](ModelTraining/train_yolov8.py)
5. [main.py](main.py)

## 环境安装

推荐 Python 3.9+。

方式 A（推荐，uv）：

```bash
uv sync
```

方式 B（pip）：

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 首次使用前必须确认的目录

拿到仓库后，除安装环境外，请先确认以下目录存在并按约定放数据：

1. 视频输入目录： [VideoSplitterTools/video](VideoSplitterTools/video)
2. 视频拆帧输出目录： [VideoSplitterTools/outputs](VideoSplitterTools/outputs)
3. 扁平数据输入根目录： [DatasetTools/Data](DatasetTools/Data)
4. 标准训练数据根目录： [Data](Data)
5. 预训练模型目录： [ModelTraining/Pre_trainedModel](ModelTraining/Pre_trainedModel)

说明：

1. [DatasetTools/Data](DatasetTools/Data) 是“原始扁平数据”输入区。
2. [Data](Data) 是“标准训练数据”输出区（以及训练脚本读取区）。
3. 预训练权重文件 .pt 需要自行下载后放入 [ModelTraining/Pre_trainedModel](ModelTraining/Pre_trainedModel)。

常用 YOLOv8 官方权重下载链接（下载后放入 [ModelTraining/Pre_trainedModel](ModelTraining/Pre_trainedModel)）：

1. yolov8n.pt: https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt
2. yolov8s.pt: https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s.pt
3. yolov8m.pt: https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8m.pt
4. yolov8l.pt: https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8l.pt
5. yolov8x.pt: https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8x.pt
6. 官方模型文档入口（可查看更多型号）：https://docs.ultralytics.com/models/yolov8/

## 数据命名与放置规则

### 1) 扁平数据集（待预处理）

每个待处理数据集应放在 [DatasetTools/Data](DatasetTools/Data) 下，目录命名建议：

1. `<前缀>_<数量>`
2. 示例：`DayByDay_51`

每个扁平数据集目录内部要求：

1. `classes.txt`
2. `images/`
3. `labels/`

必须满足：

1. `images` 与 `labels` 一一对应。
2. 标签名与图片主名一致，例如：
`images/DayByDay_000001.jpg` 对应 `labels/DayByDay_000001.txt`。
3. `classes.txt` 按行列出类别，合并脚本会优先读取该文件判断类别信息。

### 2) 标准数据集（训练/合并使用）

预处理后会在 [Data](Data) 下得到标准目录：

1. `train/images`, `train/labels`
2. `valid/images`, `valid/labels`
3. `test/images`, `test/labels`
4. `data.yaml`

## 使用流程

### 统一入口（推荐）

现在项目支持统一主菜单入口，建议优先使用：

```bash
python .\main.py
```

主菜单功能：

1. 视频拆帧
2. 扁平数据预处理（交互多选）
3. 标准数据集合并（交互多选）
4. 启动 YOLOv8 训练
5. 退出

说明：

1. 菜单内部会调用对应脚本，不影响原脚本单独运行。
2. 若你习惯分步执行，也可继续使用下面的“步骤 1 到步骤 4”命令。

### 步骤 1：视频拆帧（可选）

将视频放到 [VideoSplitterTools/video](VideoSplitterTools/video)，执行：

```bash
python .\VideoSplitterTools\split_video_frames.py
```

按提示输入序号选择视频。输出在 [VideoSplitterTools/outputs](VideoSplitterTools/outputs)。

### 步骤 2：扁平数据转标准数据

推荐命令（交互多选模式，数据来源于 [DatasetTools/Data](DatasetTools/Data)）：

```bash
python .\DatasetTools\prepare_yolo_dataset.py --force
```

说明：

1. 脚本会列出 [DatasetTools/Data](DatasetTools/Data) 下所有数据集。
2. 可输入多个序号，用空格分隔。
3. 输出会写入 [Data](Data) 下同名目录。
4. 默认使用 `block` 分块切分策略，尽量降低相邻帧跨集合造成的数据泄漏风险。

也可单数据集直传路径：

```bash
python .\DatasetTools\prepare_yolo_dataset.py --source .\DatasetTools\Data\DayByDay_51 --force
```

### 步骤 3：合并标准数据集

推荐命令（交互多选模式，数据来源于 [Data](Data)）：

```bash
python .\DatasetTools\merge_yolo_datasets.py --force
```

说明：

1. 脚本会列出 [Data](Data) 下所有数据集。
2. 可输入多个序号，用空格分隔，至少选择 2 个。
3. 输出命名默认：`<前缀1>+<前缀2>+..._<数量总和>`。

也可使用参数模式手动指定两个数据集：

```bash
python .\DatasetTools\merge_yolo_datasets.py --dataset-a Basketball_9515 --dataset-b DayByDay_51 --data-root .\Data --force
```

合并规则：

1. 合并脚本会优先读取每个数据集的 `classes.txt`，若不存在则回退读取 `data.yaml` 的 `names`。
2. 合并时会按类别名称自动重映射标签索引，避免同名类别但索引顺序不同导致语义错位。
3. 当类别集合不一致时，默认会先打印风险警告，再继续合并并做并集类别表。
4. 若你希望类别不一致时直接停止，请加参数 `--strict-class-match`。
5. 输出命名默认：`<前缀A>+<前缀B>_<数量A+数量B>`。
6. 示例：`Basketball_9515 + DayByDay_51 -> Basketball+DayByDay_9566`。

### 步骤 4：启动训练

执行：

```bash
python .\ModelTraining\train_yolov8.py
```

运行时会交互选择：

1. [Data](Data) 下的数据集项目。
2. [ModelTraining/Pre_trainedModel](ModelTraining/Pre_trainedModel) 下的 .pt 权重（需提前自行下载）。
3. 任务名（可回车使用默认值）。

训练输出：

1. 训练主输出：`ModelTraining/outputs/<任务名>/<运行名>/`
2. 论文图整理：`ModelTraining/outputs/paper_figures/<任务名>/<运行名>/`

## 使用注意事项

1. 不要把同一批高度相似帧同时分到 train 和 valid/test，避免数据泄漏导致指标虚高。
2. 虽然脚本支持类别不一致时继续合并，但这会带来标签语义混乱风险，建议优先保持类别一致。
3. 预处理或合并使用 `--force` 会覆盖同名输出目录，请先备份重要数据。
4. 训练前检查 [Data](Data) 内目标数据集的 `data.yaml` 是否存在且路径正确。
5. 训练脚本依赖 `ultralytics`，若导入失败请重新执行 `uv sync` 或 `pip install -r requirements.txt`。

## 打赏支持

如果这个项目对你有帮助，欢迎通过支付宝支持我持续维护与更新。

1. 打开支付宝，使用“扫一扫”扫描下方二维码。
2. 打赏为自愿行为，感谢你的认可与支持。

![支付宝打赏二维码](assets/alipay_donate_qr.jpg)


## 常见问题

1. 报错 `No module named ultralytics`：未安装训练依赖。
2. 报错 `Missing images/labels`：扁平数据目录结构不完整。
3. 看到类别不一致警告：表示脚本已识别到类别定义差异，结果可用但存在语义风险；如需强制拦截请使用 `--strict-class-match`。
4. 报错 `未找到预训练模型文件 (*.pt)`：请先自行下载权重文件，再放到 [ModelTraining/Pre_trainedModel](ModelTraining/Pre_trainedModel)。

