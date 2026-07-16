from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import httpx

from .config import PipelineConfig


class StructuredGenerationError(RuntimeError):
    pass


class QualityLLM:
    """Codex subscription first, local Ollama only as an automatic fallback."""

    def __init__(
        self,
        config: PipelineConfig,
        workdir: Path,
        logger: Callable[[str], None] | None = None,
        timeout_minutes: float | None = None,
        reasoning_effort: str | None = None,
        fallback_to_ollama: bool = True,
    ) -> None:
        self.config = config
        self.workdir = workdir
        self.logger = logger or (lambda _message: None)
        configured_timeout = timeout_minutes or float(config.get("codex_timeout_minutes", 45))
        self.timeout_seconds = max(30, round(configured_timeout * 60))
        self.reasoning_effort = reasoning_effort
        self.fallback_to_ollama = fallback_to_ollama

    def generate_json(
        self,
        prompt: str,
        schema: dict[str, Any],
        images: list[Path] | None = None,
        check_cancel: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        try:
            return self._codex(prompt, schema, images or [], check_cancel)
        except Exception as error:
            if check_cancel:
                check_cancel()
            if not self.fallback_to_ollama:
                raise
            self.logger(f"Codex unavailable, using local-strong: {error}")
            result = self._ollama(prompt, schema)
            if check_cancel:
                check_cancel()
            return result

    def _codex(
        self,
        prompt: str,
        schema: dict[str, Any],
        images: list[Path],
        check_cancel: Callable[[], None] | None,
    ) -> dict[str, Any]:
        executable = shutil.which(str(self.config.get("codex_command", "codex")))
        if not executable:
            raise StructuredGenerationError("codex executable was not found")
        temp_root = self.workdir / "logs" / ".codex"
        temp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temp_root) as temporary:
            temp = Path(temporary)
            schema_path = temp / "schema.json"
            output_path = temp / "response.json"
            schema_path.write_text(json.dumps(schema, ensure_ascii=False), encoding="utf-8")
            command = [
                executable,
                "exec",
                "--skip-git-repo-check",
                "--ignore-rules",
                "--sandbox",
                "read-only",
                "--ephemeral",
                "--output-schema",
                str(schema_path),
                "-o",
                str(output_path),
            ]
            if self.reasoning_effort:
                command.extend(("-c", f'model_reasoning_effort="{self.reasoning_effort}"'))
            for image in images[:2]:
                command.extend(("-i", str(image)))
            command.append("-")
            env = os.environ.copy()
            env["NO_COLOR"] = "1"
            creation_flags = (
                getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0
            )
            process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=self.workdir,
                env=env,
                creationflags=creation_flags,
            )
            direct_prompt = (
                "Do not inspect the workspace and do not call tools. "
                "Answer the request directly with data matching the JSON schema.\n\n"
                + prompt
            )
            stdout, stderr = _communicate_cancellable(
                process,
                direct_prompt,
                self.timeout_seconds,
                check_cancel,
            )
            if process.returncode != 0:
                detail = (stderr or stdout)[-1200:].strip()
                raise StructuredGenerationError(f"codex exited {process.returncode}: {detail}")
            if not output_path.exists():
                raise StructuredGenerationError("codex did not create its structured output")
            return _load_json(output_path.read_text(encoding="utf-8"))

    def _ollama(self, prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        base = str(self.config.get("ollama_url", "http://127.0.0.1:11434")).rstrip("/")
        payload = {
            "model": self.config.get("ollama_model", "local-strong"),
            "stream": False,
            "format": schema,
            "options": {"temperature": 0.35, "num_ctx": 32768},
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a meticulous film director and storyboard artist. "
                        "Return only data matching the supplied JSON schema."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
        }
        with httpx.Client(timeout=self.timeout_seconds) as client:
            response = client.post(f"{base}/api/chat", json=payload)
            response.raise_for_status()
            content = response.json().get("message", {}).get("content", "")
        return _load_json(content)


def _load_json(value: str) -> dict[str, Any]:
    text = value.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1]).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as error:
        left, right = text.find("{"), text.rfind("}")
        if left < 0 or right <= left:
            raise StructuredGenerationError("model response is not JSON") from error
        parsed = json.loads(text[left : right + 1])
    if not isinstance(parsed, dict):
        raise StructuredGenerationError("model response must be a JSON object")
    return parsed


def object_schema(properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": required or list(properties),
        "additionalProperties": False,
    }


def _terminate_process_tree(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            check=False,
            capture_output=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    else:
        process.kill()


def _communicate_cancellable(
    process: subprocess.Popen[str],
    input_text: str,
    timeout_seconds: int,
    check_cancel: Callable[[], None] | None,
) -> tuple[str, str]:
    deadline = time.monotonic() + timeout_seconds
    pending_input: str | None = input_text
    last_timeout: subprocess.TimeoutExpired | None = None
    try:
        while True:
            if check_cancel:
                check_cancel()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise StructuredGenerationError(
                    f"codex timed out after {timeout_seconds // 60} minutes"
                ) from last_timeout
            try:
                return process.communicate(
                    input=pending_input,
                    timeout=min(0.25, remaining),
                )
            except subprocess.TimeoutExpired as error:
                last_timeout = error
                pending_input = None
    except BaseException:
        _terminate_process_tree(process)
        try:
            process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()
        raise
