from __future__ import annotations
"""该文件用于合并多个标准 YOLO 数据集，并在类别不一致时给出风险提示后继续合并。"""

import argparse
import ast
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple


NAME_PATTERN = re.compile(r"_(?P<count>\d+)")


@dataclass(frozen=True)
class DatasetInfo:
    path: Path
    name: str
    prefix: str
    class_names: List[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge two standardized YOLO datasets (train/valid/test layout)."
    )
    parser.add_argument("--dataset-a", required=False, help="Dataset folder name or path")
    parser.add_argument("--dataset-b", required=False, help="Dataset folder name or path")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("Data"),
        help="Dataset root, default is Data/",
    )
    parser.add_argument(
        "--output-name",
        default=None,
        help="Optional override for output dataset name. If omitted, naming rule is used.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite destination folder if it exists",
    )
    parser.add_argument(
        "--strict-class-match",
        action="store_true",
        help="类别不一致时直接报错并停止（默认是警告后继续合并）",
    )
    return parser.parse_args()


def list_dataset_dirs(data_root: Path) -> List[Path]:
    if not data_root.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist: {data_root}")
    return sorted([p for p in data_root.iterdir() if p.is_dir()], key=lambda p: p.name.lower())


def parse_multi_select(raw_input_value: str, max_index: int) -> List[int]:
    parts = [p for p in raw_input_value.strip().split() if p]
    if not parts:
        raise ValueError("No selection provided")

    selected: List[int] = []
    for token in parts:
        if not token.isdigit():
            raise ValueError(f"Invalid token: {token}")
        idx = int(token)
        if idx < 1 or idx > max_index:
            raise ValueError(f"Index out of range: {idx}")
        if idx not in selected:
            selected.append(idx)

    if len(selected) < 2:
        raise ValueError("Please select at least 2 datasets")
    return selected


def choose_datasets_interactive(data_root: Path) -> List[Path]:
    candidates = list_dataset_dirs(data_root)
    if not candidates:
        raise FileNotFoundError(f"No datasets found under: {data_root}")

    print("可用标准数据集（来源: Data）:")
    for i, ds in enumerate(candidates, start=1):
        print(f"{i}. {ds.name}")

    while True:
        raw = input("请输入要合并的数据集序号，可多选并用空格分隔（例如: 1 2 5）: ")
        try:
            indices = parse_multi_select(raw, max_index=len(candidates))
            return [candidates[i - 1] for i in indices]
        except ValueError as exc:
            print(f"输入无效: {exc}")


def resolve_dataset_path(dataset_arg: str, data_root: Path) -> Path:
    arg_path = Path(dataset_arg)
    if arg_path.exists():
        return arg_path.resolve()
    fallback = (data_root / dataset_arg).resolve()
    if fallback.exists():
        return fallback
    raise FileNotFoundError(f"Dataset not found: {dataset_arg}")


def parse_dataset_prefix(dataset_name: str) -> str:
    # 允许类似 "DayByDay_51 - 副本" 这类目录名，前缀取最后一个 _数字 前面的部分。
    matches = list(NAME_PATTERN.finditer(dataset_name))
    if not matches:
        return dataset_name.strip()

    last = matches[-1]
    prefix = dataset_name[: last.start()].strip()
    if not prefix:
        return dataset_name.strip()
    return prefix


def read_class_names_from_txt(classes_txt: Path) -> List[str]:
    lines = [line.strip() for line in classes_txt.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"Classes file is empty: {classes_txt}")
    return lines


def read_class_names_from_yaml(data_yaml: Path) -> List[str]:
    content = data_yaml.read_text(encoding="utf-8").splitlines()
    names_line = next((line for line in content if line.strip().startswith("names:")), None)
    if names_line is None:
        raise ValueError(f"Could not find 'names' in {data_yaml}")
    _, value = names_line.split(":", maxsplit=1)
    class_names = ast.literal_eval(value.strip())
    if not isinstance(class_names, list) or not class_names:
        raise ValueError(f"Invalid names list in {data_yaml}")
    return [str(x) for x in class_names]


def read_class_names(dataset_path: Path) -> List[str]:
    classes_txt = dataset_path / "classes.txt"
    if classes_txt.is_file():
        return read_class_names_from_txt(classes_txt)
    return read_class_names_from_yaml(dataset_path / "data.yaml")


def validate_standard_structure(dataset_path: Path) -> None:
    required_paths = [
        dataset_path / "data.yaml",
        dataset_path / "train" / "images",
        dataset_path / "train" / "labels",
        dataset_path / "valid" / "images",
        dataset_path / "valid" / "labels",
        dataset_path / "test" / "images",
        dataset_path / "test" / "labels",
    ]
    missing = [str(p) for p in required_paths if not p.exists()]
    if missing:
        text = "\n".join(missing)
        raise FileNotFoundError(f"Dataset is not in standard format: {dataset_path}\nMissing:\n{text}")


def load_dataset_info(dataset_path: Path) -> DatasetInfo:
    validate_standard_structure(dataset_path)
    prefix = parse_dataset_prefix(dataset_path.name)
    class_names = read_class_names(dataset_path)
    return DatasetInfo(
        path=dataset_path,
        name=dataset_path.name,
        prefix=prefix,
        class_names=class_names,
    )


def ensure_output_layout(output_dir: Path, force: bool) -> None:
    if output_dir.exists():
        if not force:
            raise FileExistsError(f"Output dataset already exists: {output_dir}. Use --force to overwrite.")
        shutil.rmtree(output_dir)

    for split in ("train", "valid", "test"):
        (output_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (output_dir / split / "labels").mkdir(parents=True, exist_ok=True)


def unique_target_path(target_dir: Path, file_name: str, dataset_tag: str) -> Path:
    candidate = target_dir / file_name
    if not candidate.exists():
        return candidate

    stem = Path(file_name).stem
    suffix = Path(file_name).suffix
    tagged = target_dir / f"{dataset_tag}__{stem}{suffix}"
    if not tagged.exists():
        return tagged

    idx = 1
    while True:
        name = f"{dataset_tag}__{stem}_{idx}{suffix}"
        numbered = target_dir / name
        if not numbered.exists():
            return numbered
        idx += 1


def remap_label_file(label_path: Path, class_name_to_index: Dict[str, int], dataset_class_names: List[str]) -> List[str]:
    remapped_lines: List[str] = []
    for raw_line in label_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue

        parts = line.split()
        try:
            source_class_index = int(parts[0])
        except ValueError as exc:
            raise ValueError(f"Invalid class index in label file {label_path}: {line}") from exc

        if source_class_index < 0 or source_class_index >= len(dataset_class_names):
            raise ValueError(
                f"Class index out of range in {label_path}: {source_class_index}, class count={len(dataset_class_names)}"
            )

        class_name = dataset_class_names[source_class_index]
        target_index = class_name_to_index[class_name]
        parts[0] = str(target_index)
        remapped_lines.append(" ".join(parts))

    return remapped_lines


def copy_split_from_dataset(
    dataset: DatasetInfo,
    split: str,
    output_dir: Path,
    class_name_to_index: Dict[str, int],
) -> int:
    src_img_dir = dataset.path / split / "images"
    src_lab_dir = dataset.path / split / "labels"

    image_files = sorted([p for p in src_img_dir.iterdir() if p.is_file()])
    copied = 0

    for image_path in image_files:
        label_path = src_lab_dir / f"{image_path.stem}.txt"
        if not label_path.is_file():
            raise FileNotFoundError(
                f"Missing label for image: {image_path.name} in dataset {dataset.name} split {split}"
            )

        dst_img = unique_target_path(output_dir / split / "images", image_path.name, dataset.prefix)
        dst_lab = (output_dir / split / "labels" / f"{dst_img.stem}.txt")

        shutil.copy2(image_path, dst_img)
        remapped = remap_label_file(label_path, class_name_to_index, dataset.class_names)
        dst_lab.write_text("\n".join(remapped) + ("\n" if remapped else ""), encoding="utf-8")
        copied += 1

    return copied


def write_dataset_metadata(output_dir: Path, class_names: List[str]) -> None:
    yaml_lines = [
        "train: ../train/images",
        "val: ../valid/images",
        "test: ../test/images",
        "",
        f"nc: {len(class_names)}",
        f"names: {class_names}",
        "",
    ]
    (output_dir / "data.yaml").write_text("\n".join(yaml_lines), encoding="utf-8")
    (output_dir / "classes.txt").write_text("\n".join(class_names) + "\n", encoding="utf-8")


def count_dataset_samples(dataset: DatasetInfo) -> int:
    total = 0
    for split in ("train", "valid", "test"):
        total += len([p for p in (dataset.path / split / "images").iterdir() if p.is_file()])
    return total


def auto_output_name(datasets: List[DatasetInfo]) -> str:
    prefixes = "+".join(ds.prefix for ds in datasets)
    count_sum = sum(count_dataset_samples(ds) for ds in datasets)
    return f"{prefixes}_{count_sum}"


def build_merged_class_names(datasets: List[DatasetInfo]) -> List[str]:
    merged: List[str] = []
    for ds in datasets:
        for name in ds.class_names:
            if name not in merged:
                merged.append(name)
    return merged


def build_class_name_to_index(class_names: List[str]) -> Dict[str, int]:
    return {name: idx for idx, name in enumerate(class_names)}


def print_class_mismatch_warning(datasets: List[DatasetInfo]) -> None:
    print("[WARN] 检测到数据集类别列表不一致，仍将继续合并。")
    print("[WARN] 风险：不同数据集的类别索引语义可能不同，训练结果可能出现标签语义混乱。")
    for ds in datasets:
        print(f"[WARN] {ds.name}: {ds.class_names}")


def main() -> None:
    args = parse_args()

    data_root = args.data_root.resolve()
    if args.dataset_a and args.dataset_b:
        dataset_paths = [
            resolve_dataset_path(args.dataset_a, data_root),
            resolve_dataset_path(args.dataset_b, data_root),
        ]
    elif not args.dataset_a and not args.dataset_b:
        dataset_paths = choose_datasets_interactive(data_root)
    else:
        raise ValueError("请同时提供 --dataset-a 和 --dataset-b，或都不提供并使用交互多选模式。")

    datasets = [load_dataset_info(p) for p in dataset_paths]

    base_classes = datasets[0].class_names
    mismatch = any(ds.class_names != base_classes for ds in datasets[1:])
    if mismatch:
        if args.strict_class_match:
            raise ValueError("类别不一致，且已启用 --strict-class-match，合并已停止。")
        print_class_mismatch_warning(datasets)

    merged_class_names = build_merged_class_names(datasets)
    class_name_to_index = build_class_name_to_index(merged_class_names)

    output_name = args.output_name or auto_output_name(datasets)
    output_dir = data_root / output_name

    ensure_output_layout(output_dir, force=args.force)

    split_stats: Dict[str, int] = {"train": 0, "valid": 0, "test": 0}
    for split in ("train", "valid", "test"):
        for ds in datasets:
            split_stats[split] += copy_split_from_dataset(ds, split, output_dir, class_name_to_index)

    write_dataset_metadata(
        output_dir=output_dir,
        class_names=merged_class_names,
    )

    total = split_stats["train"] + split_stats["valid"] + split_stats["test"]
    print(f"[DONE] Merged dataset written to: {output_dir}")
    print(
        f"[SPLIT] train={split_stats['train']} valid={split_stats['valid']} test={split_stats['test']} total={total}"
    )


if __name__ == "__main__":
    main()
