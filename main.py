"""该文件是项目统一入口，提供拆帧、预处理、合并与训练的一站式菜单。"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent

FEATURES = {
    "1": ("视频拆帧", "VideoSplitterTools/split_video_frames.py"),
    "2": ("扁平数据预处理（交互多选）", "DatasetTools/prepare_yolo_dataset.py"),
    "3": ("标准数据集合并（交互多选）", "DatasetTools/merge_yolo_datasets.py"),
    "4": ("启动 YOLOv8 训练", "ModelTraining/train_yolov8.py"),
}


def run_script(script_relative_path: str, script_label: str) -> None:
    script_path = ROOT_DIR / script_relative_path
    if not script_path.is_file():
        print(f"[错误] 未找到脚本: {script_path}")
        return

    print(f"\n[开始] {script_label}")
    print(f"[脚本] {script_path}")
    result = subprocess.run([sys.executable, str(script_path)], check=False)
    if result.returncode == 0:
        print(f"[完成] {script_label}\n")
    else:
        print(f"[失败] {script_label}，退出码: {result.returncode}\n")


def print_menu() -> None:
    print("=" * 60)
    print("ModelTraining 统一入口")
    print("1. 视频拆帧")
    print("2. 扁平数据预处理（交互多选）")
    print("3. 标准数据集合并（交互多选）")
    print("4. 启动 YOLOv8 训练")
    print("5. 退出")
    print("=" * 60)


def run_feature_menu(feature_label: str, script_relative_path: str) -> None:
    while True:
        print("-" * 60)
        print(f"当前功能: {feature_label}")
        print("1. 开始执行")
        print("2. 返回主菜单")
        print("-" * 60)
        choice = input("请输入序号并回车: ").strip()

        if choice == "2":
            print("已返回主菜单。\n")
            return

        if choice != "1":
            print("输入无效，请输入 1 或 2。\n")
            continue

        run_script(script_relative_path, feature_label)

        while True:
            print("1. 再运行一次当前功能")
            print("2. 返回主菜单")
            post = input("请输入序号并回车: ").strip()
            if post == "1":
                break
            if post == "2":
                print("已返回主菜单。\n")
                return
            print("输入无效，请输入 1 或 2。\n")


def main() -> None:
    while True:
        print_menu()
        choice = input("请输入序号并回车: ").strip()

        if choice in FEATURES:
            label, script = FEATURES[choice]
            run_feature_menu(label, script)
        elif choice == "5":
            print("已退出。")
            break
        else:
            print("输入无效，请输入 1 到 5。\n")


if __name__ == "__main__":
    main()
