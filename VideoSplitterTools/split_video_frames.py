"""该文件用于按指定频率拆分视频帧，并将图片输出到对应目录。"""

import argparse
from pathlib import Path
from typing import Optional

import cv2


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".m4v"}
SCRIPT_DIR = Path(__file__).resolve().parent

# ===== 用户优先修改区（先读这一块） =====
# 每秒导出多少张图片（例如 1.0 / 2.0 / 5.0）
CONFIG_FPS = 1.0
# 输入视频目录
CONFIG_VIDEO_DIR = "video"
# 输出目录
CONFIG_OUTPUT_DIR = "outputs"
# 输出图片格式: jpg / jpeg / png
CONFIG_IMAGE_EXT = "jpg"


def resolve_dir_path(dir_value: str) -> Path:
    path_obj = Path(dir_value)
    if path_obj.is_absolute():
        return path_obj
    return SCRIPT_DIR / path_obj


def choose_video_file(video_files: list[Path]) -> Optional[Path]:
    print("\n检测到以下视频文件：")
    for idx, video_path in enumerate(video_files, start=1):
        print(f"{idx}. {video_path.name}")

    while True:
        user_input = input("请输入要处理的视频序号（输入 q 退出）: ").strip().lower()
        if user_input == "q":
            return None

        if not user_input.isdigit():
            print("输入无效，请输入数字序号。")
            continue

        selected_index = int(user_input)
        if 1 <= selected_index <= len(video_files):
            return video_files[selected_index - 1]

        print(f"输入超出范围，请输入 1 到 {len(video_files)} 之间的数字。")


def extract_frames_from_video(video_path: Path, output_root: Path, fps_to_save: float, image_ext: str) -> int:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[跳过] 无法打开视频: {video_path}")
        return 0

    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if src_fps <= 0:
        src_fps = 25.0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    save_every_n = max(int(round(src_fps / fps_to_save)), 1)

    video_name = video_path.stem
    output_dir = output_root / video_name
    output_dir.mkdir(parents=True, exist_ok=True)

    frame_idx = 0
    saved_idx = 1

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_idx % save_every_n == 0:
            output_file = output_dir / f"{video_name}_{saved_idx:06d}.{image_ext}"
            cv2.imwrite(str(output_file), frame)
            saved_idx += 1

        frame_idx += 1

    cap.release()
    saved_count = saved_idx - 1
    print(
        f"[完成] {video_path.name} -> 保存 {saved_count} 张 | 源FPS: {src_fps:.2f} | 总帧数: {total_frames}"
    )
    return saved_count


def main() -> None:
    parser = argparse.ArgumentParser(description="按指定每秒图片数从 video 文件夹提取视频帧")
    parser.add_argument(
        "--video-dir",
        default=CONFIG_VIDEO_DIR,
        help="输入视频目录，默认: video",
    )
    parser.add_argument(
        "--output-dir",
        default=CONFIG_OUTPUT_DIR,
        help="输出目录，默认: outputs",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=CONFIG_FPS,
        help="每秒保存图片数量，默认: 1.0",
    )
    parser.add_argument(
        "--ext",
        default=CONFIG_IMAGE_EXT,
        choices=["jpg", "png", "jpeg"],
        help="输出图片格式，默认: jpg",
    )
    args = parser.parse_args()

    if args.fps <= 0:
        raise ValueError("--fps 必须大于 0")

    video_dir = resolve_dir_path(args.video_dir)
    output_dir = resolve_dir_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not video_dir.exists() or not video_dir.is_dir():
        raise FileNotFoundError(f"视频目录不存在: {video_dir}")

    video_files = sorted(
        p for p in video_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )

    if not video_files:
        print(f"未在目录中找到视频文件: {video_dir}")
        return

    selected_video = choose_video_file(video_files)
    if selected_video is None:
        print("已取消处理。")
        return

    print(f"开始处理: {selected_video.name}")
    saved_count = extract_frames_from_video(selected_video, output_dir, args.fps, args.ext)
    print(f"处理完成，共保存 {saved_count} 张图片。")


if __name__ == "__main__":
    main()
