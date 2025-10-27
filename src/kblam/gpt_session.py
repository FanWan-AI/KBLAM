"""Qwen (DashScope) client wrappers used across KBLaM."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, cast

try:
    from openai import OpenAI
    from openai._exceptions import OpenAIError
    from openai.types.chat import ChatCompletionMessageParam
except ImportError as exc:  # pragma: no cover - dependency resolution
    raise ImportError("The 'openai' package is required. Install it with 'pip install openai'.") from exc


DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_SYSTEM_MSG = "You are a helpful assistant."
DEFAULT_PROMPT = "Hello!"
ENV_FILENAME = ".env"

_ENV_CACHE: Optional[Dict[str, str]] = None


def _project_root() -> Path:
    # src/kblam/gpt_session.py -> project root is two levels up
    return Path(__file__).resolve().parents[2]


def _load_env_pairs() -> Dict[str, str]:
    global _ENV_CACHE
    if _ENV_CACHE is not None:
        return _ENV_CACHE

    env_path = _project_root() / ENV_FILENAME
    pairs: Dict[str, str] = {}
    if env_path.exists():
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            normalized = line.replace("：", ":", 1)
            if "=" in normalized:
                key, _, value = normalized.partition("=")
            elif ":" in normalized:
                key, _, value = normalized.partition(":")
            else:
                continue
            key = key.strip()
            if not key:
                continue
            value = value.strip().strip('"').strip("'")
            pairs[key] = value
            upper = key.upper()
            if upper not in pairs:
                pairs[upper] = value
    _ENV_CACHE = pairs
    return pairs


def _lookup(env: Dict[str, str], keys: Iterable[str], default: Optional[str] = None) -> Optional[str]:
    for key in keys:
        if key in env and env[key]:
            return env[key]
    return default


def _pick(*values: Optional[str], default: Optional[str] = None) -> Optional[str]:
    for value in values:
        if value:
            return value
    return default


class LocalGPT:
    """Thin wrapper around the DashScope (Qwen) OpenAI-compatible API."""

    def __init__(
        self,
        model_name: str,
        endpoint_url: Optional[str] = None,
        system_msg: str = DEFAULT_SYSTEM_MSG,
        api_key: Optional[str] = None,
        max_retries: int = 3,
        temperature: float = 1.0,
        max_tokens: int = 4096,
        top_p: float = 0.95,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        seed: Optional[int] = None,
        request_timeout: float = 120.0,
    ) -> None:
        env = _load_env_pairs()
        self.api_key = _pick(
            api_key,
            os.getenv("DASHSCOPE_API_KEY"),
            env.get("DASHSCOPE_API_KEY"),
            env.get("dashscope_api_key"),
            os.getenv("OPENAI_API_KEY"),
            env.get("OPENAI_API_KEY"),
        )
        if not self.api_key:
            raise ValueError("Missing DashScope API key. Set DASHSCOPE_API_KEY in the environment or .env.")

        self.base_url = _pick(
            endpoint_url,
            os.getenv("DASHSCOPE_BASE_URL"),
            env.get("DASHSCOPE_BASE_URL"),
            env.get("dashscope_base_url"),
            DEFAULT_BASE_URL,
        )
        self.base_url = (self.base_url or DEFAULT_BASE_URL).rstrip("/")

        self.model_name = model_name
        self.system_msg = system_msg
        self.max_retries = max_retries
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.top_p = top_p
        self.frequency_penalty = frequency_penalty
        self.presence_penalty = presence_penalty
        self.seed = seed
        self.request_timeout = request_timeout

        self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    def set_seed(self, seed: int) -> None:
        self.seed = seed

    def api_call_chat(self, messages: List[Dict[str, str]]) -> Optional[str]:
        backoff = 1.5
        last_error: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self._client.chat.completions.create(
                    model=self.model_name,
                    messages=cast(Sequence[ChatCompletionMessageParam], messages),
                    temperature=self.temperature,
                    top_p=self.top_p,
                    max_tokens=self.max_tokens,
                    frequency_penalty=self.frequency_penalty,
                    presence_penalty=self.presence_penalty,
                    seed=self.seed,
                    timeout=self.request_timeout,
                )
                if response and response.choices:
                    return response.choices[0].message.content
                return None
            except OpenAIError as err:
                last_error = err
            except Exception as err:  # pragma: no cover - unexpected failures
                last_error = err
            if attempt < self.max_retries:
                time.sleep(min(backoff ** attempt, 8.0))
        if last_error:
            raise RuntimeError(f"Qwen chat request failed: {last_error}")
        return None

    def generate_response(self, prompt: str) -> Optional[str]:
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": self.system_msg},
            {"role": "user", "content": prompt},
        ]
        return self.api_call_chat(messages)

    def generate_embedding(self, text: str) -> Optional[list[float]]:
        # DashScope's OpenAI-compatible endpoint does not serve embeddings currently.
        return None


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Interact with Qwen via DashScope")
    parser.add_argument("prompt", nargs="?", default=DEFAULT_PROMPT, help="Prompt to send to the model")
    parser.add_argument("--model_name", default=_lookup(_load_env_pairs(), ("model", "MODEL", "QWEN_MODEL", "qwen_model"), "qwen-plus"))
    parser.add_argument("--endpoint_url", default=None, help="Override DashScope base URL")
    parser.add_argument("--api_key", default=None, help="DashScope API key (defaults to env/.env)")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max_tokens", type=int, default=4096)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--system_msg", default=DEFAULT_SYSTEM_MSG)
    parser.add_argument("--max_retries", type=int, default=3)
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    client = LocalGPT(
        model_name=args.model_name,
        endpoint_url=args.endpoint_url,
        system_msg=args.system_msg,
        api_key=args.api_key,
        max_retries=args.max_retries,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        top_p=args.top_p,
    )

    response = client.generate_response(args.prompt)
    payload: Dict[str, Any] = {"ok": response is not None, "response": response}
    print(json.dumps(payload, ensure_ascii=False))
    return 0 if response is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
