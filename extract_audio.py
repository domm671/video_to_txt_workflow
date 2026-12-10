import subprocess


def extract_audio(ffmpeg, video, audio):
    subprocess.run([
        ffmpeg, "-nostdin", "-loglevel", "error", "-protocol_whitelist", "file", "-i", str(video),
        "-map", "0:a:0", "-map_metadata", "-1", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(audio),
    ], check=True)
