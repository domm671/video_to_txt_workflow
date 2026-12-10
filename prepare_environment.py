import os
import shutil
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def python_with_dependencies():
    python = Path(sys.executable)
    if sys.prefix == sys.base_prefix:
        venv = BASE_DIR / ".venv"
        python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        if not python.is_file():
            subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True)

    check = [str(python), "-c", "from faster_whisper import WhisperModel; from opencc import OpenCC"]
    if subprocess.run(check, capture_output=True).returncode != 0:
        print("检查到 Python 依赖缺失或无法导入，正在执行 pip 安装……", flush=True)
        subprocess.run([str(python), "-m", "pip", "install", "faster-whisper", "OpenCC"], check=True)
        subprocess.run(check, check=True)
    return str(python)


def ffmpeg_executable():
    if ffmpeg := shutil.which("ffmpeg"):
        return ffmpeg

    if os.name == "nt" and (winget := shutil.which("winget")):
        links_dir = Path(os.environ["LOCALAPPDATA"]) / "Microsoft" / "WinGet" / "Links"
        ffmpeg = links_dir / "ffmpeg.exe"
        if not ffmpeg.is_file():
            print("未找到 FFmpeg，正在通过 WinGet 安装……", flush=True)
            subprocess.run([
                winget, "install", "--id", "Gyan.FFmpeg", "--exact", "--source", "winget",
                "--scope", "user", "--no-upgrade", "--accept-package-agreements",
                "--accept-source-agreements",
            ], check=True)
        if ffmpeg.is_file():
            return str(ffmpeg)
        if ffmpeg := shutil.which("ffmpeg"):
            return ffmpeg
        raise RuntimeError("WinGet 已执行安装。请打开新的终端，让更新后的 PATH 生效，再重试。")

    raise RuntimeError("未找到 FFmpeg。请安装 FFmpeg 并将其加入 PATH。Windows 可安装 WinGet 后重试。")
