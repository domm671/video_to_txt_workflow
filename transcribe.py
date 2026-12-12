import argparse
import subprocess
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory

from extract_audio import extract_audio
from prepare_environment import BASE_DIR, ffmpeg_executable


DEVICES = ("cuda", "cpu", "a770")


def add_language_argument(parser):
    parser.add_argument("--language", choices=("zh", "en"), default="zh", help="音频语言（zh 中文，en 英文，默认 zh）")


def transcribe_audio(audio, output, device, language):
    if device == "a770":
        with TemporaryDirectory() as directory:
            wav = Path(directory) / "audio.wav"
            extract_audio(ffmpeg_executable(), audio, wav)
            transcribe_aila(wav, output, language)
        return

    from faster_whisper import WhisperModel
    from opencc import OpenCC

    with (BASE_DIR / "config.toml").open("rb") as config:
        model_path = BASE_DIR / Path(tomllib.load(config)["model_path"])

    print(f"正在加载本地 Whisper Small 模型（{device}）……", flush=True)
    model = WhisperModel(str(model_path), device=device, compute_type="int8", local_files_only=True)
    print("模型加载成功，开始识别……", flush=True)
    segments, _ = model.transcribe(str(audio), language=language, beam_size=3, vad_filter=True)

    cc = OpenCC("t2s") if language == "zh" else None
    lines = []
    for segment in segments:
        if text := segment.text.strip():
            if cc is not None:
                text = cc.convert(text)
            print(text, flush=True)
            lines.append(text + "\n")

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(lines), encoding="utf-8-sig")
    print(f"\n识别完成！输出文件：{output}", flush=True)


def transcribe_aila(wav, output, language):
    with (BASE_DIR / "config.toml").open("rb") as config:
        settings = tomllib.load(config)
    aila_root = settings.get("aila_root")
    if not isinstance(aila_root, str) or not aila_root.strip():
        raise ValueError("请在 config.toml 中设置 Aila 的安装目录 aila_root。")
    aila_model_path = settings.get("aila_model_path")
    if not isinstance(aila_model_path, str) or not aila_model_path.strip():
        raise ValueError("请在 config.toml 中设置 Aila 的模型目录 aila_model_path。")

    root = (BASE_DIR / Path(aila_root).expanduser()).resolve()
    executable = root / "aila_runtime" / "Aila.exe"
    if not executable.is_file():
        raise FileNotFoundError(f"找不到 Aila 运行时：{executable}。请检查 config.toml 中的 aila_root。")
    model = (BASE_DIR / Path(aila_model_path).expanduser()).resolve()
    weights = model / "model.safetensors"
    if not weights.is_file():
        raise FileNotFoundError(f"找不到 Aila 模型权重：{weights}。请检查 config.toml 中的 aila_model_path。")

    print("正在使用 Aila Qwen3-ASR（Intel Arc）转录……", flush=True)
    forced_language = {"zh": "Chinese", "en": "English"}[language]
    result = subprocess.run([
        str(executable), "--model", str(model), "--transcribe", str(wav.resolve()),
        "--asr-segment", "30", "--log-level", "warning", "--forced-lang", forced_language,
    ], cwd=root, capture_output=True)
    diagnostics = result.stderr.decode("utf-8", errors="replace").strip()
    if result.returncode:
        details = diagnostics or result.stdout.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Aila 转录失败（退出码 {result.returncode}）。\n{details}".strip())

    # Aila 0.4.0 在转录正文后附加语言和耗时两行。
    lines = result.stdout.decode("utf-8-sig").strip().splitlines()
    if (
        len(lines) < 3
        or not lines[-2].startswith("[Language] ")
        or not lines[-1].startswith("[Audio: ")
        or not lines[-1].endswith("]")
    ):
        raise RuntimeError("Aila 未返回完整的转录正文、语言和耗时。")
    transcript = "\n".join(lines[:-2]).strip()
    if diagnostics:
        print(diagnostics, flush=True)
    print("\n".join(lines[-2:]), flush=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(transcript + "\n", encoding="utf-8-sig")
    print(f"识别完成！输出文件：{output}", flush=True)
    return transcript


def transcribe_with_fallback(python, audio, raw_file, language, device="auto"):
    command = [python, str(BASE_DIR / "transcribe.py"), str(audio), str(raw_file)]
    language_option = ["--language", language]
    if device == "auto":
        gpu = subprocess.run([*command, "cuda", *language_option])
        if gpu.returncode:
            if gpu.returncode in (-2, 130, 0xC000013A, -1073741510):
                raise KeyboardInterrupt
            print(f"GPU 转录失败（退出码 {gpu.returncode}），切换到 CPU……", flush=True)
            subprocess.run([*command, "cpu", *language_option], check=True)
    else:
        subprocess.run([*command, device, *language_option], check=True)
    transcript = raw_file.read_text(encoding="utf-8-sig").strip()
    if not transcript:
        raise RuntimeError("Whisper 未识别到可用的语音文本。")
    return transcript


def interactive_main(device):
    parser = argparse.ArgumentParser(description=f"使用 {device} 在本地转录音频")
    add_language_argument(parser)
    args = parser.parse_args()
    audio = Path(input("请输入音频文件路径：").strip().strip('"')).expanduser()
    output = BASE_DIR / "txt" / f"{audio.stem}.txt"
    transcribe_audio(audio.absolute(), output, device, args.language)


def main():
    parser = argparse.ArgumentParser(description="在本地转录音频")
    parser.add_argument("audio", type=Path, help="音频文件路径")
    parser.add_argument("output", type=Path, help="输出 TXT 路径")
    parser.add_argument("device", choices=DEVICES, help="转录设备（a770 使用 Aila）")
    add_language_argument(parser)
    args = parser.parse_args()
    transcribe_audio(args.audio, args.output, args.device, args.language)


if __name__ == "__main__":
    main()
