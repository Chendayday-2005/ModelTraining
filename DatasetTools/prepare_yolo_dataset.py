from __future__ import annotations
"""该文件用于将扁平 YOLO 数据集转换为标准 train/valid/test 目录结构。"""

import argparse
import math
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple


REFERENCE_SPLIT_COUNTS = (6662, 1893, 960)
SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class SamplePair:
    image_path: Path
    label_path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert flat YOLO dataset (images/labels/classes.txt) into train/valid/test format."
    )
    parser.add_argument(
        "--source",
        type=Path,
        required=False,
        help="Source dataset path, e.g. DatasetTools/Data/DayByDay_51",
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path("DatasetTools/Data"),
        help="Used for interactive mode, defaults to DatasetTools/Data",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("Data"),
        help="Output root path. Converted dataset will be written to <output-root>/<dataset_name>",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Shuffle seed for deterministic split",
    )
    parser.add_argument(
        "--split-strategy",
        choices=["block", "random"],
        default="block",
        help="切分策略：block(默认，降低相邻帧泄漏) 或 random",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=20,
        help="block 切分时每个块的样本数，默认 20",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite output dataset folder if it already exists",
    )
    return parser.parse_args()


def list_sample_pairs(source: Path) -> List[SamplePair]:
    images_dir = source / "images"
    labels_dir = source / "labels"
    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise FileNotFoundError(f"Missing images/labels directories under: {source}")

    image_files = [p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTS]
    image_files.sort()

    pairs: List[SamplePair] = []
    missing_labels: List[str] = []

    for image_path in image_files:
        label_path = labels_dir / f"{image_path.stem}.txt"
        if not label_path.is_file():
            missing_labels.append(label_path.name)
            continue
        pairs.append(SamplePair(image_path=image_path, label_path=label_path))

    if missing_labels:
        preview = ", ".join(missing_labels[:8])
        raise ValueError(
            f"Found {len(missing_labels)} images without labels. Examples: {preview}"
        )

    if not pairs:
        raise ValueError(f"No image/label pairs found under: {source}")

    return pairs


def ratio_from_reference_counts() -> Tuple[float, float, float]:
    total = sum(REFERENCE_SPLIT_COUNTS)
    return tuple(c / total for c in REFERENCE_SPLIT_COUNTS)


def compute_split_counts(total: int, ratios: Sequence[float]) -> Tuple[int, int, int]:
    if total <= 0:
        raise ValueError("Total sample count must be > 0")

    raw = [total * r for r in ratios]
    counts = [math.floor(x) for x in raw]
    remainder = total - sum(counts)

    fractions = sorted(enumerate([raw[i] - counts[i] for i in range(len(counts))]), key=lambda x: x[1], reverse=True)
    for idx, _ in fractions[:remainder]:
        counts[idx] += 1

    if sum(counts) != total:
        raise RuntimeError("Split count allocation failed")

    return counts[0], counts[1], counts[2]


def chunk_by_counts(items: Sequence[SamplePair], counts: Tuple[int, int, int]) -> Tuple[List[SamplePair], List[SamplePair], List[SamplePair]]:
    train_count, valid_count, test_count = counts
    train = list(items[:train_count])
    valid = list(items[train_count : train_count + valid_count])
    test = list(items[train_count + valid_count : train_count + valid_count + test_count])
    return train, valid, test


def chunk_by_block_strategy(
    items: Sequence[SamplePair],
    counts: Tuple[int, int, int],
    randomizer: random.Random,
    block_size: int,
) -> Tuple[List[SamplePair], List[SamplePair], List[SamplePair]]:
    if block_size <= 0:
        raise ValueError("block_size must be > 0")

    blocks: List[List[SamplePair]] = []
    for i in range(0, len(items), block_size):
        blocks.append(list(items[i : i + block_size]))

    randomizer.shuffle(blocks)

    train_target, valid_target, test_target = counts
    train: List[SamplePair] = []
    valid: List[SamplePair] = []
    test: List[SamplePair] = []

    for block in blocks:
        train_gap = train_target - len(train)
        valid_gap = valid_target - len(valid)
        test_gap = test_target - len(test)

        if train_gap >= valid_gap and train_gap >= test_gap:
            train.extend(block)
        elif valid_gap >= test_gap:
            valid.extend(block)
        else:
            test.extend(block)

    all_items = train + valid + test
    if len(all_items) != len(items):
        raise RuntimeError("Block split failed: sample count mismatch")

    # 纠偏到目标数量，优先从超额集合尾部移动到不足集合。
    def move_one(src: List[SamplePair], dst: List[SamplePair]) -> bool:
        if not src:
            return False
        dst.append(src.pop())
        return True

    while len(train) > train_target:
        if len(valid) < valid_target and move_one(train, valid):
            continue
        if len(test) < test_target and move_one(train, test):
            continue
        break

    while len(valid) > valid_target:
        if len(train) < train_target and move_one(valid, train):
            continue
        if len(test) < test_target and move_one(valid, test):
            continue
        break

    while len(test) > test_target:
        if len(train) < train_target and move_one(test, train):
            continue
        if len(valid) < valid_target and move_one(test, valid):
            continue
        break

    return train, valid, test


def reset_output(output_dir: Path, force: bool) -> None:
    if output_dir.exists():
        if not force:
            raise FileExistsError(f"Output dataset already exists: {output_dir}. Use --force to overwrite.")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)


def ensure_standard_dirs(dataset_dir: Path) -> None:
    for split in ("train", "valid", "test"):
        (dataset_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (dataset_dir / split / "labels").mkdir(parents=True, exist_ok=True)


def copy_pairs(pairs: Iterable[SamplePair], split_dir: Path) -> int:
    copied = 0
    for pair in pairs:
        target_image = split_dir / "images" / pair.image_path.name
        target_label = split_dir / "labels" / pair.label_path.name

        shutil.copy2(pair.image_path, target_image)
        shutil.copy2(pair.label_path, target_label)
        copied += 1
    return copied


def create_reference_like_files(dataset_dir: Path, class_names: List[str]) -> None:
    yaml_lines = [
        "train: ../train/images",
        "val: ../valid/images",
        "test: ../test/images",
        "",
        f"nc: {len(class_names)}",
        f"names: {class_names}",
        "",
    ]
    (dataset_dir / "data.yaml").write_text("\n".join(yaml_lines), encoding="utf-8")
    (dataset_dir / "classes.txt").write_text("\n".join(class_names) + "\n", encoding="utf-8")


def parse_dataset_prefix(dataset_name: str) -> str:
    if "_" not in dataset_name:
        return dataset_name
    return dataset_name.rsplit("_", maxsplit=1)[0]


def read_classes(source: Path) -> List[str]:
    classes_file = source / "classes.txt"
    if not classes_file.is_file():
        raise FileNotFoundError(f"Missing classes file: {classes_file}")
    classes = [line.strip() for line in classes_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not classes:
        raise ValueError(f"No class names found in: {classes_file}")
    return classes


def list_dataset_dirs(source_root: Path) -> List[Path]:
    if not source_root.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist: {source_root}")
    return sorted([p for p in source_root.iterdir() if p.is_dir()], key=lambda p: p.name.lower())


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
    return selected


def choose_sources_interactive(source_root: Path) -> List[Path]:
    candidates = list_dataset_dirs(source_root)
    if not candidates:
        raise FileNotFoundError(f"No datasets found under: {source_root}")

    print("可用数据集（来源: DatasetTools/Data）:")
    for i, ds in enumerate(candidates, start=1):
        print(f"{i}. {ds.name}")

    while True:
        raw = input("请输入要处理的数据集序号，可多选并用空格分隔（例如: 1 3 5）: ")
        try:
            indices = parse_multi_select(raw, max_index=len(candidates))
            return [candidates[i - 1] for i in indices]
        except ValueError as exc:
            print(f"输入无效: {exc}")


def convert_one_dataset(
    source: Path,
    output_root: Path,
    seed: int,
    force: bool,
    split_strategy: str,
    block_size: int,
) -> None:
    source = source.resolve()
    output_root = output_root.resolve()
    dataset_name = source.name
    output_dataset = output_root / dataset_name

    classes = read_classes(source)
    pairs = list_sample_pairs(source)

    randomizer = random.Random(seed)
    ordered_pairs = list(pairs)

    ratios = ratio_from_reference_counts()
    counts = compute_split_counts(total=len(ordered_pairs), ratios=ratios)
    if split_strategy == "block":
        train_pairs, valid_pairs, test_pairs = chunk_by_block_strategy(
            ordered_pairs, counts, randomizer, block_size
        )
    else:
        shuffled_pairs = list(ordered_pairs)
        randomizer.shuffle(shuffled_pairs)
        train_pairs, valid_pairs, test_pairs = chunk_by_counts(shuffled_pairs, counts)

    reset_output(output_dataset, force=force)
    ensure_standard_dirs(output_dataset)

    train_copied = copy_pairs(train_pairs, output_dataset / "train")
    valid_copied = copy_pairs(valid_pairs, output_dataset / "valid")
    test_copied = copy_pairs(test_pairs, output_dataset / "test")

    create_reference_like_files(
        dataset_dir=output_dataset,
        class_names=classes,
    )

    print(f"[DONE] Converted dataset written to: {output_dataset}")
    print(f"[SPLIT] train={train_copied} valid={valid_copied} test={test_copied} total={train_copied + valid_copied + test_copied}")


def main() -> None:
    args = parse_args()

    if args.source:
        sources = [args.source]
    else:
        sources = choose_sources_interactive(args.source_root.resolve())

    failed = False
    for source in sources:
        try:
            convert_one_dataset(
                source=source,
                output_root=args.output_root,
                seed=args.seed,
                force=args.force,
                split_strategy=args.split_strategy,
                block_size=args.block_size,
            )
        except Exception as exc:  # noqa: BLE001  # 批处理场景下记录错误并继续处理其余数据集。
            failed = True
            print(f"[ERROR] Failed converting {source}: {exc}")

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
