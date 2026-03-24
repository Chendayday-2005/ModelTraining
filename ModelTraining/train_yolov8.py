"""该文件用于交互式选择数据集与预训练权重，并执行 YOLOv8 训练与结果归档。"""

from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import shutil

from ultralytics import YOLO


SCRIPT_DIR = Path(__file__).resolve().parent

# ===== 用户优先修改区（先读这一块） =====
# 数据集目录（每个项目一个子目录）
CONFIG_DATA_ROOT = "../Data"
# 预训练模型目录（会遍历 *.pt）
CONFIG_PRETRAINED_MODEL_DIR = "Pre_trainedModel"

# 输出根目录（会按任务名拆分子目录）
CONFIG_OUTPUT_ROOT_DIR = "outputs"
# 论文图片根目录（会按任务名和运行名拆分）
CONFIG_PAPER_FIGURE_ROOT = "outputs/paper_figures"
# 训练目录名前缀
CONFIG_RUN_NAME_PREFIX = "basketball_merge"

# 训练参数（依据 yolo_finetune_guide.md 推荐）
CONFIG_EPOCHS = 150
CONFIG_BATCH = 16
CONFIG_IMGSZ = 640
CONFIG_LR0 = 0.01
CONFIG_FREEZE: Optional[int] = None
CONFIG_PATIENCE = 50
CONFIG_WORKERS = 8
CONFIG_OPTIMIZER = "auto"
CONFIG_AMP = True

# 数据增强（篮球场景推荐）
CONFIG_FLIPUD = 0.0
CONFIG_DEGREES = 0.0
CONFIG_MOSAIC = 1.0
CONFIG_MIXUP = 0.0

# 常用数据集 yaml 文件名优先级
DATASET_YAML_CANDIDATES = ["dataset.yaml", "data.yaml"]


def is_valid_dataset_yaml(yaml_path: Path) -> bool:
    if not yaml_path.exists() or not yaml_path.is_file():
        return False

    try:
        lines = [line.strip() for line in yaml_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except OSError:
        return False

    has_train = any(line.startswith("train:") for line in lines)
    has_val = any(line.startswith("val:") or line.startswith("valid:") for line in lines)
    has_names = any(line.startswith("names:") for line in lines)
    return has_train and has_val and has_names


def resolve_path(path_value: str) -> Path:
    path_obj = Path(path_value)
    if path_obj.is_absolute():
        return path_obj
    return (SCRIPT_DIR / path_obj).resolve()


def sanitize_name(raw_name: str) -> str:
    safe_chars = []
    for ch in raw_name.strip():
        if ch.isalnum() or ch in {"-", "_"}:
            safe_chars.append(ch)
        elif ch in {" ", "."}:
            safe_chars.append("_")

    cleaned = "".join(safe_chars).strip("_")
    return cleaned or "task"


def list_subdirs(root_dir: Path) -> List[Path]:
    if not root_dir.exists():
        return []
    return sorted([item for item in root_dir.iterdir() if item.is_dir()], key=lambda item: item.name.lower())


def find_dataset_yaml_files(project_dir: Path) -> List[Path]:
    existing: List[Path] = []

    for candidate in DATASET_YAML_CANDIDATES:
        candidate_path = project_dir / candidate
        if is_valid_dataset_yaml(candidate_path):
            existing.append(candidate_path)

    all_yaml = sorted(project_dir.glob("*.yaml"), key=lambda item: item.name.lower())
    all_yml = sorted(project_dir.glob("*.yml"), key=lambda item: item.name.lower())
    for yaml_file in [*all_yaml, *all_yml]:
        if yaml_file not in existing and is_valid_dataset_yaml(yaml_file):
            existing.append(yaml_file)

    return existing


def list_weight_files(model_dir: Path) -> List[Path]:
    if not model_dir.exists():
        return []
    return sorted(model_dir.glob("*.pt"), key=lambda item: item.name.lower())


def prompt_index_selection(items: Sequence[Path], title: str) -> Tuple[int, Path]:
    print(f"\n{title}")
    for index, item in enumerate(items, start=1):
        print(f"{index}. {item.name}")

    while True:
        raw_input_value = input("请输入序号并回车: ").strip()
        if not raw_input_value.isdigit():
            print("输入无效，请输入数字序号。")
            continue

        selected_index = int(raw_input_value)
        if 1 <= selected_index <= len(items):
            return selected_index, items[selected_index - 1]

        print(f"序号超出范围，请输入 1 到 {len(items)}。")


def choose_dataset_yaml(data_root_dir: Path) -> Tuple[Path, str]:
    dataset_projects = list_subdirs(data_root_dir)
    if not dataset_projects:
        raise FileNotFoundError(f"未找到数据集项目目录: {data_root_dir}")

    _, selected_project = prompt_index_selection(dataset_projects, "可用数据集项目：")
    yaml_files = find_dataset_yaml_files(selected_project)
    if not yaml_files:
        raise FileNotFoundError(f"在项目目录中未找到 yaml 配置文件: {selected_project}")

    if len(yaml_files) == 1:
        selected_yaml = yaml_files[0]
        print(f"已自动选择数据集配置: {selected_yaml.name}")
        return selected_yaml, selected_project.name

    _, selected_yaml = prompt_index_selection(yaml_files, f"项目 {selected_project.name} 下有多个 yaml，请选择：")
    return selected_yaml, selected_project.name


def choose_pretrained_weight(model_root_dir: Path) -> Path:
    weight_files = list_weight_files(model_root_dir)
    if not weight_files:
        raise FileNotFoundError(f"未找到预训练模型文件 (*.pt): {model_root_dir}")

    _, selected_weight = prompt_index_selection(weight_files, "可用预训练模型：")
    return selected_weight


def choose_task_name(default_task_name: str) -> str:
    raw_task_name = input(f"请输入任务名（默认: {default_task_name}）: ").strip()
    if not raw_task_name:
        return default_task_name
    return sanitize_name(raw_task_name)


def collect_paper_figures(run_dir: Path, paper_run_dir: Path) -> List[Path]:
    paper_run_dir.mkdir(parents=True, exist_ok=True)

    static_files = [
        "results.png",
        "PR_curve.png",
        "P_curve.png",
        "R_curve.png",
        "F1_curve.png",
        "confusion_matrix.png",
        "confusion_matrix_normalized.png",
        "labels.jpg",
        "labels_correlogram.jpg",
    ]

    copied_files: List[Path] = []

    for file_name in static_files:
        source_file = run_dir / file_name
        if source_file.exists():
            target_file = paper_run_dir / file_name
            shutil.copy2(source_file, target_file)
            copied_files.append(target_file)

    for pattern in ["train_batch*.jpg", "val_batch*.jpg"]:
        for source_file in sorted(run_dir.glob(pattern)):
            target_file = paper_run_dir / source_file.name
            shutil.copy2(source_file, target_file)
            copied_files.append(target_file)

    return copied_files


def build_train_args(dataset_yaml: Path, output_project_dir: Path, run_name: str) -> Dict[str, object]:
    return {
        "data": str(dataset_yaml),
        "epochs": CONFIG_EPOCHS,
        "batch": CONFIG_BATCH,
        "imgsz": CONFIG_IMGSZ,
        "lr0": CONFIG_LR0,
        "freeze": CONFIG_FREEZE,
        "patience": CONFIG_PATIENCE,
        "workers": CONFIG_WORKERS,
        "optimizer": CONFIG_OPTIMIZER,
        "verbose": True,
        "flipud": CONFIG_FLIPUD,
        "degrees": CONFIG_DEGREES,
        "mosaic": CONFIG_MOSAIC,
        "mixup": CONFIG_MIXUP,
        "project": str(output_project_dir),
        "name": run_name,
        "exist_ok": False,
        "amp": CONFIG_AMP,
    }


def clear_dataset_label_caches(dataset_root: Path) -> int:
    removed = 0
    for cache_file in dataset_root.rglob("*.cache"):
        try:
            cache_file.unlink()
            removed += 1
        except OSError:
            # 缓存删除失败时不阻断训练流程。
            pass
    return removed


def main() -> None:
    data_root_dir = resolve_path(CONFIG_DATA_ROOT)
    pretrained_model_dir = resolve_path(CONFIG_PRETRAINED_MODEL_DIR)
    output_root_dir = resolve_path(CONFIG_OUTPUT_ROOT_DIR)
    paper_figure_root = resolve_path(CONFIG_PAPER_FIGURE_ROOT)

    dataset_yaml, dataset_project_name = choose_dataset_yaml(data_root_dir)
    selected_weight = choose_pretrained_weight(pretrained_model_dir)

    default_task_name = sanitize_name(f"{dataset_project_name}_{selected_weight.stem}")
    task_name = choose_task_name(default_task_name)

    task_output_dir = output_root_dir / task_name
    task_paper_root_dir = paper_figure_root / task_name

    output_root_dir.mkdir(parents=True, exist_ok=True)
    task_output_dir.mkdir(parents=True, exist_ok=True)
    paper_figure_root.mkdir(parents=True, exist_ok=True)
    task_paper_root_dir.mkdir(parents=True, exist_ok=True)

    run_name = f"{CONFIG_RUN_NAME_PREFIX}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    weights = str(selected_weight)

    print("=" * 60)
    print("开始训练 YOLOv8")
    print(f"数据集配置: {dataset_yaml}")
    print(f"模型权重: {weights}")
    print(f"任务名: {task_name}")
    print(f"任务输出目录: {task_output_dir}")
    print(f"本次运行名: {run_name}")
    print("=" * 60)

    removed_cache_count = clear_dataset_label_caches(dataset_yaml.parent)
    if removed_cache_count > 0:
        print(f"已清理数据集缓存文件: {removed_cache_count} 个")

    model = YOLO(weights)
    train_args = build_train_args(dataset_yaml, task_output_dir, run_name)
    results = model.train(**train_args)

    run_dir = Path(results.save_dir)
    paper_run_dir = task_paper_root_dir / run_name
    copied_files = collect_paper_figures(run_dir, paper_run_dir)

    summary_file = paper_run_dir / "run_summary.txt"
    summary_lines = [
        f"run_name: {run_name}",
        f"task_name: {task_name}",
        f"run_dir: {run_dir}",
        f"best_weight: {run_dir / 'weights' / 'best.pt'}",
        f"last_weight: {run_dir / 'weights' / 'last.pt'}",
        "",
        "train_args:",
    ]
    for key, value in train_args.items():
        summary_lines.append(f"- {key}: {value}")
    summary_lines.append("")
    summary_lines.append("paper_figures:")
    for copied in copied_files:
        summary_lines.append(f"- {copied}")

    summary_file.write_text("\n".join(summary_lines), encoding="utf-8")

    print("\n训练完成")
    print(f"模型目录: {run_dir}")
    print(f"论文图片目录: {paper_run_dir}")
    print(f"论文图片数量: {len(copied_files)}")
    print(f"摘要文件: {summary_file}")


if __name__ == "__main__":
    main()
