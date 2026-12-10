import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

from edit_transcript import api_settings, edit_transcript
from extract_audio import extract_audio
from prepare_environment import BASE_DIR, ffmpeg_executable, python_with_dependencies
from transcribe import DEVICES, add_language_argument, transcribe_aila, transcribe_with_fallback


def run(video, settings, language="zh", device="auto"):
    print("[1/4] 检查转录依赖和 FFmpeg……", flush=True)
    python = python_with_dependencies() if device != "a770" else None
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

        print(f"[3/4] 本地转录音频（{device}）……", flush=True)
        if device == "a770":
            transcript = transcribe_aila(audio, raw_file, language)
        else:
            transcript = transcribe_with_fallback(python, audio, raw_file, language, device)
        raw_file.replace(output / f"{video.stem}_原始转录.txt")

    print(f"[4/4] 一次提交全文（{len(transcript)} 字符），等待勘误和 Markdown 整理结果……", flush=True)
    edit_transcript(settings, transcript, output, video.stem)
    return output


def main():
    parser = argparse.ArgumentParser(description="视频转录、AI 勘误和 Markdown 整理")
    parser.add_argument("video", type=Path, help="本地视频文件路径")
    parser.add_argument(
        "--device", choices=("auto", *DEVICES), default="auto",
        help="转录设备（默认 auto：CUDA 失败时回退 CPU；a770 使用 Aila）",
    )
    add_language_argument(parser)
    args = parser.parse_args()
    try:
        video = args.video.expanduser().resolve(strict=True)
        if not video.is_file():
            raise ValueError(f"请输入视频文件路径：{video}")
        output = run(video, api_settings(BASE_DIR / "api_config.toml"), args.language, args.device)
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
