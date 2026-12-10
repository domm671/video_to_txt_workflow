import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

from edit_transcript import api_settings, edit_transcript
from extract_audio import extract_audio
from prepare_environment import ffmpeg_executable, python_with_dependencies
from transcribe import BASE_DIR, add_language_argument, transcribe_with_fallback


def run(video, settings, language="zh"):
    print("[1/4] 检查 Python 依赖和 FFmpeg……", flush=True)
    python = python_with_dependencies()
    ffmpeg = ffmpeg_executable()

    output_root = BASE_DIR / "txt"
    output_root.mkdir(exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix=f"{video.stem[:50]}-", dir=output_root))
    print(f"输出目录：{output}", flush=True)
    with tempfile.TemporaryDirectory(dir=output) as temp_dir:
        audio = Path(temp_dir) / "audio.wav"
        raw_file = Path(temp_dir) / "raw.txt"
        print("[2/4] 提取第一条音轨……", flush=True)
        extract_audio(ffmpeg, video, audio)

        print("[3/4] 使用本地 Whisper 尝试 GPU 转录……", flush=True)
        transcript = transcribe_with_fallback(python, audio, raw_file, language)
        raw_file.replace(output / f"{video.stem}_原始转录.txt")

    print(f"[4/4] 一次提交全文（{len(transcript)} 字符），等待勘误和 Markdown 整理结果……", flush=True)
    edit_transcript(settings, transcript, output, video.stem)
    return output


def main():
    parser = argparse.ArgumentParser(description="视频转录、AI 勘误和 Markdown 整理")
    parser.add_argument("video", type=Path, help="本地视频文件路径")
    add_language_argument(parser)
    args = parser.parse_args()
    try:
        video = args.video.expanduser().resolve(strict=True)
        if not video.is_file():
            raise ValueError(f"请输入视频文件路径：{video}")
        output = run(video, api_settings(BASE_DIR / "api_config.toml"), args.language)
        print(f"处理完成：{output}")
    except subprocess.CalledProcessError as error:
        print(f"处理失败：{Path(error.cmd[0]).name} 退出码 {error.returncode}，请查看上方错误。", file=sys.stderr)
        return 1
    except (OSError, RuntimeError, ValueError) as error:
        print(f"处理失败：{error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("处理已中断。", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
