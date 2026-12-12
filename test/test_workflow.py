import io
import json
import unittest
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import HTTPError

from edit_transcript import CORRECTED_MARKER, MARKDOWN_MARKER, api_settings, complete
from workflow import run


class WorkflowTests(unittest.TestCase):
    def test_api_settings_reads_toml(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "api_config.toml"
            path.write_text(
                'base_url = "https://example.com/v1/"\nmodel = "test-model"\napi_key = "test-key"\n',
                encoding="utf-8-sig",
            )
            self.assertEqual(
                api_settings(path), ("https://example.com/v1/chat/completions", "test-key", "test-model", {})
            )

    def test_api_settings_rejects_incomplete_config(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "api_config.toml"
            path.write_text('api_key = ""\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "请在 api_config.toml 中填写"):
                api_settings(path)

    @patch("edit_transcript.urlopen")
    def test_ark_stream_uses_pi_request_parameters_and_collects_only_answer(self, urlopen):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "api_config.toml"
            path.write_text(
                'base_url = "https://ark.cn-beijing.volces.com/api/plan/v3"\n'
                'model = "deepseek-v4.1-flash"\napi_key = "test-key"\n'
                'stream = true\nmax_completion_tokens = 393216\nreasoning_effort = "low"\n',
                encoding="utf-8",
            )
            settings = api_settings(path)

        corrected = "这是校订正文。"
        markdown = "## 校订正文\n\n这是校订正文。"
        events = [
            {"choices": [{"delta": {"reasoning_content": "中间推理"}}]},
            {"choices": [{"delta": {"content": f"{CORRECTED_MARKER}\n{corrected}\n{MARKDOWN_MARKER[:-3]}"}}]},
            {"choices": [{"delta": {"content": f"{MARKDOWN_MARKER[-3:]}\n{markdown}"}}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"completion_tokens": 120}},
        ]
        data = "".join(f"data: {json.dumps(event, ensure_ascii=False)}\n\n" for event in events)
        urlopen.return_value = io.BytesIO((data + "data: [DONE]\n\n").encode("utf-8"))
        self.assertEqual(complete(settings, "原文"), (corrected, markdown))
        urlopen.assert_called_once()
        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "https://ark.cn-beijing.volces.com/api/plan/v3/chat/completions")
        payload = json.loads(request.data)
        self.assertEqual(payload["model"], "deepseek-v4.1-flash")
        self.assertEqual(payload["max_completion_tokens"], 393216)
        self.assertTrue(payload["stream"])
        self.assertEqual(payload["stream_options"], {"include_usage": True})
        self.assertEqual(payload["reasoning_effort"], "low")
        self.assertNotIn("max_tokens", payload)

    @patch("edit_transcript.urlopen")
    def test_aila_stream_sends_sampling_parameters_without_an_output_limit(self, urlopen):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "api_config.toml"
            path.write_text(
                'base_url = "http://127.0.0.1:18080/v1"\n'
                'model = "Qwen4-35B-A3B-BNB-NF4"\napi_key = "aila-local"\n'
                'stream = true\ntemperature = 1\ntop_p = 0.95\n'
                'enable_thinking = true\ntop_k = 20\nrepetition_penalty = 1\nreasoning_effort = "low"\n',
                encoding="utf-8",
            )
            settings = api_settings(path)

        corrected = "校订后的正文。"
        markdown = f"## 正文\n\n{corrected}"
        events = [
            {"choices": [{"delta": {"role": "assistant"}}], "usage": None},
            {"choices": [{"delta": {"reasoning_content": "推理片段"}}], "usage": None},
            {"choices": [{"delta": {"content": f"{CORRECTED_MARKER}\n{corrected}\n{MARKDOWN_MARKER}\n{markdown}"}}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": None},
            {"choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": 60, "total_tokens": 80}},
        ]
        data = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
        urlopen.return_value = io.BytesIO((data + "data: [DONE]\n\n").encode("utf-8"))
        with patch("builtins.print") as progress:
            self.assertEqual(complete(settings, "原文"), (corrected, markdown))
        progress.assert_any_call("模型共使用 80 tokens。", flush=True)
        urlopen.assert_called_once()
        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "http://127.0.0.1:18080/v1/chat/completions")
        self.assertEqual(request.get_header("Authorization"), "Bearer aila-local")
        payload = json.loads(request.data)
        self.assertEqual(payload.pop("model"), "Qwen4-35B-A3B-BNB-NF4")
        self.assertEqual(payload.pop("messages")[-1], {"role": "user", "content": "原文"})
        self.assertEqual(payload, {
            "stream": True, "stream_options": {"include_usage": True},
            "temperature": 1, "top_p": 0.95, "top_k": 20,
            "enable_thinking": True, "repetition_penalty": 1, "reasoning_effort": "low",
        })

    @patch("edit_transcript.urlopen")
    def test_http_error_reports_service_details_and_masks_the_key(self, urlopen):
        endpoint = "http://127.0.0.1:18080/v1/chat/completions"
        error = {"error": {"code": "invalid_parameter", "param": "max_tokens", "message": "Out of range (test-key)"}}
        urlopen.side_effect = HTTPError(endpoint, 400, "Bad Request", {}, io.BytesIO(json.dumps(error).encode("utf-8")))
        with self.assertRaisesRegex(RuntimeError, r"HTTP 400.*invalid_parameter / max_tokens / Out of range") as raised:
            complete((endpoint, "test-key", "test-model", {"max_tokens": 1048576}), "原文")
        self.assertNotIn("test-key", str(raised.exception))

    def test_api_settings_rejects_invalid_reasoning_effort(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "api_config.toml"
            for value in ('""', '"   "', "1", "true"):
                with self.subTest(value=value):
                    path.write_text(
                        'base_url = "https://example.com/v1"\nmodel = "test-model"\napi_key = "test-key"\n'
                        f'reasoning_effort = {value}\n', encoding="utf-8",
                    )
                    with self.assertRaisesRegex(ValueError, "reasoning_effort"):
                        api_settings(path)

    @patch("edit_transcript.urlopen")
    def test_interrupted_stream_is_rejected(self, urlopen):
        urlopen.return_value = io.BytesIO(b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n')
        settings = ("https://example.com/chat/completions", "test-key", "test-model", {"stream": True})
        with self.assertRaisesRegex(RuntimeError, "未返回完整"):
            complete(settings, "原文")

    @patch("edit_transcript.urlopen")
    def test_full_transcript_and_both_outputs_use_one_request(self, urlopen):
        transcript = "这是连续的原始段落。\n" * 600
        corrected = "这是一段校订后的正文。"
        markdown = f"## 正文\r\n\r\n{corrected}"
        content = f"{CORRECTED_MARKER}\r\n{corrected}\r\n{MARKDOWN_MARKER}\r\n{markdown}"
        response = {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}
        urlopen.return_value = io.BytesIO(json.dumps(response).encode("utf-8"))
        settings = ("https://example.com/chat/completions", "test-key", "test-model", {"max_tokens": 8000})

        self.assertEqual(complete(settings, transcript), (corrected, markdown.replace("\r\n", "\n")))
        urlopen.assert_called_once()
        payload = json.loads(urlopen.call_args.args[0].data)
        self.assertEqual(payload["messages"][1]["content"], transcript)
        self.assertEqual(payload["max_tokens"], 8000)

    def test_output_files_include_original_video_name(self):
        def transcribe(command, **kwargs):
            if command[0] == "python":
                self.assertEqual(command[4:], ["cuda", "--language", "zh"])
                Path(command[3]).write_text("原始转录。", encoding="utf-8-sig")
            return CompletedProcess(command, 0)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "原视频 名称.第二期.mp4"
            with (
                patch("workflow.BASE_DIR", root),
                patch("workflow.python_with_dependencies", return_value="python"),
                patch("workflow.ffmpeg_executable", return_value="ffmpeg"),
                patch("subprocess.run", side_effect=transcribe),
                patch("edit_transcript.complete", return_value=("校订稿。", "## 正文\n\n校订稿。")),
            ):
                output = run(video, ())

            expected = {
                f"{video.stem}_原始转录.txt": "原始转录。",
                f"{video.stem}_勘误后.txt": "校订稿。",
                f"{video.stem}_勘误后.md": "## 正文\n\n校订稿。",
            }
            self.assertEqual({file.name for file in output.iterdir()}, set(expected))
            for name, content in expected.items():
                self.assertEqual((output / name).read_text(encoding="utf-8-sig").strip(), content)

    def test_english_transcription_keeps_language_after_gpu_fallback(self):
        transcript = "This is an English recording."

        def transcribe(command, **kwargs):
            if command[0] == "python":
                if command[4] == "cuda":
                    return CompletedProcess(command, 1)
                Path(command[3]).write_text(transcript, encoding="utf-8-sig")
            return CompletedProcess(command, 0)

        with (
            TemporaryDirectory() as directory,
            patch("workflow.BASE_DIR", Path(directory)),
            patch("workflow.python_with_dependencies", return_value="python"),
            patch("workflow.ffmpeg_executable", return_value="ffmpeg"),
            patch("subprocess.run", side_effect=transcribe) as subprocess_run,
            patch("edit_transcript.complete", return_value=(transcript, transcript)) as complete_transcript,
        ):
            run(Path(directory) / "english.mp4", (), language="en")

        self.assertEqual(
            [call.args[0][4:] for call in subprocess_run.call_args_list[1:]],
            [["cuda", "--language", "en"], ["cpu", "--language", "en"]],
        )
        complete_transcript.assert_called_once_with((), transcript)

    def test_a770_workflow_reuses_extracted_audio_and_saves_only_transcript(self):
        transcript = "First line.\nSecond line."
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            aila = root / "Aila 安装"
            executable = aila / "aila_runtime" / "Aila.exe"
            model = root / "独立模型目录" / "自定义 ASR 模型"
            executable.parent.mkdir(parents=True)
            model.mkdir(parents=True)
            executable.touch()
            (model / "model.safetensors").touch()
            (root / "config.toml").write_text(
                'aila_root = "Aila 安装"\naila_model_path = "独立模型目录/自定义 ASR 模型"\n',
                encoding="utf-8",
            )
            video = root / "英文 视频.mp4"

            stdout = b"First line.\r\nSecond line.\r\n[Language] English\r\n[Audio: 6.0s]\r\n"

            with (
                patch("workflow.BASE_DIR", root),
                patch("transcribe.BASE_DIR", root),
                patch("workflow.python_with_dependencies") as python_dependencies,
                patch("workflow.ffmpeg_executable", return_value="ffmpeg"),
                patch("subprocess.run", side_effect=[
                    CompletedProcess("ffmpeg", 0), CompletedProcess("Aila.exe", 0, stdout=stdout, stderr=b""),
                ]) as subprocess_run,
                patch("edit_transcript.complete", return_value=(transcript, transcript)) as complete_transcript,
            ):
                output = run(video, (), language="en", device="a770")

            python_dependencies.assert_not_called()
            ffmpeg_call, aila_call = subprocess_run.call_args_list
            wav = ffmpeg_call.args[0][-1]
            self.assertEqual(aila_call.args[0], [
                str(executable), "--model", str(model), "--transcribe", wav,
                "--asr-segment", "30", "--log-level", "warning", "--forced-lang", "English",
            ])
            self.assertEqual(aila_call.kwargs["cwd"], aila)
            self.assertEqual(
                (output / f"{video.stem}_原始转录.txt").read_text(encoding="utf-8-sig"), transcript + "\n",
            )
            complete_transcript.assert_called_once_with((), transcript)

    @patch("edit_transcript.urlopen")
    def test_response_missing_markdown_is_rejected(self, urlopen):
        content = f"{CORRECTED_MARKER}\n校订后的正文。"
        response = {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}
        urlopen.return_value = io.BytesIO(json.dumps(response).encode("utf-8"))
        with self.assertRaisesRegex(RuntimeError, "返回格式有误"):
            complete(("https://example.com/chat/completions", "test-key", "test-model", {}), "原文")

    @patch("edit_transcript.urlopen")
    def test_truncated_completion_is_rejected(self, urlopen):
        response = {"choices": [{"finish_reason": "length", "message": {"content": "不完整"}}]}
        urlopen.return_value = io.BytesIO(json.dumps(response).encode("utf-8"))
        with self.assertRaisesRegex(RuntimeError, "达到长度上限"):
            complete(("https://example.com/chat/completions", "test-key", "test-model", {}), "原文")
