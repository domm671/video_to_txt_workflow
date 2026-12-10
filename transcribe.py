import argparse
import subprocess
import tomllib
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent


def add_language_argument(parser):
    parser.add_argument("--language", choices=("zh", "en"), default="zh", help="音频语言（zh 中文，en 英文，默认 zh）")


def transcribe_audio(audio, output, device, language):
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


def transcribe_with_fallback(python, audio, raw_file, language):
    command = [python, str(BASE_DIR / "transcribe.py"), str(audio), str(raw_file)]
    language_option = ["--language", language]
    gpu = subprocess.run([*command, "cuda", *language_option])
    if gpu.returncode:
        if gpu.returncode in (-2, 130, 0xC000013A, -1073741510):
            raise KeyboardInterrupt
        print(f"GPU 转录失败（退出码 {gpu.returncode}），切换到 CPU……", flush=True)
        subprocess.run([*command, "cpu", *language_option], check=True)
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
    parser.add_argument("device", choices=("cuda", "cpu"), help="转录设备")
    add_language_argument(parser)
    args = parser.parse_args()
    transcribe_audio(args.audio, args.output, args.device, args.language)


if __name__ == "__main__":
    main()
