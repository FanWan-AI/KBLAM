"""Utility to validate Azure OpenAI chat deployments."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple, Type


DEFAULT_PROMPT = "Hi, can you confirm you are reachable?"
DEFAULT_API_VERSION = "2024-02-15-preview"
DEFAULT_DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
ENV_FILENAME = ".env"

_OPENAI_MODULE: Any | None = None
_AZURE_OPENAI_CLIENT_CLASS: Any | None = None
_OPENAI_ERROR_CLASS: Type[BaseException] | None = None
_GENERAL_OPENAI_CLIENT_CLASS: Any | None = None


def _get_openai_module() -> Any:
    global _OPENAI_MODULE
    if _OPENAI_MODULE is not None:
        return _OPENAI_MODULE
    try:
        _OPENAI_MODULE = importlib.import_module("openai")
        return _OPENAI_MODULE
    except ModuleNotFoundError as exc:  # pragma: no cover - dependency resolution
        raise RuntimeError(
            "The 'openai' package is required. Install it with 'pip install openai'."
        ) from exc


def _get_openai_error_class() -> Type[BaseException]:
    global _OPENAI_ERROR_CLASS
    if _OPENAI_ERROR_CLASS is None:
        try:
            exceptions_module = importlib.import_module("openai._exceptions")
            _OPENAI_ERROR_CLASS = getattr(exceptions_module, "OpenAIError", Exception)
        except ModuleNotFoundError:  # pragma: no cover - compatibility fallback
            _OPENAI_ERROR_CLASS = Exception
    assert _OPENAI_ERROR_CLASS is not None
    return _OPENAI_ERROR_CLASS


def _get_azure_openai_client_class() -> Any:
    global _AZURE_OPENAI_CLIENT_CLASS
    if _AZURE_OPENAI_CLIENT_CLASS is not None:
        return _AZURE_OPENAI_CLIENT_CLASS
    module = _get_openai_module()
    client_cls = getattr(module, "AzureOpenAI", None)
    if client_cls is None:
        raise RuntimeError(
            "AzureOpenAI client not available in installed 'openai' package; update the library."
        )
    _AZURE_OPENAI_CLIENT_CLASS = client_cls
    return client_cls


def _get_general_openai_client_class() -> Any:
    global _GENERAL_OPENAI_CLIENT_CLASS
    if _GENERAL_OPENAI_CLIENT_CLASS is not None:
        return _GENERAL_OPENAI_CLIENT_CLASS
    module = _get_openai_module()
    client_cls = getattr(module, "OpenAI", None)
    if client_cls is None:
        raise RuntimeError(
            "OpenAI client not available in installed 'openai' package; update the library."
        )
    _GENERAL_OPENAI_CLIENT_CLASS = client_cls
    return client_cls


def _build_azure_client(api_key: str, endpoint: str, api_version: str) -> Any:
    client_cls = _get_azure_openai_client_class()
    return client_cls(api_key=api_key, azure_endpoint=endpoint, api_version=api_version)


def ping_azure(
    api_key: str,
    endpoint: str,
    deployment_name: str,
    prompt: str = DEFAULT_PROMPT,
    api_version: str = DEFAULT_API_VERSION,
) -> Tuple[bool, str]:
    """Issue a minimal chat completion request to verify connectivity."""
    client = _build_azure_client(api_key, endpoint, api_version)
    error_cls = _get_openai_error_class()
    try:
        completion = client.chat.completions.create(
            model=deployment_name,
            messages=[
                {"role": "system", "content": "You are a connectivity probe."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=16,
        )
        message = completion.choices[0].message.content if completion.choices else ""
        return True, message or "Received empty response"
    except Exception as err:  # Catch OpenAI error specifically when possible
        if isinstance(err, error_cls):
            return False, f"OpenAIError: {err}"
        return False, f"Unexpected error: {err}"


def ping_qwen(
    api_key: str,
    base_url: str,
    model_name: str,
    prompt: str = DEFAULT_PROMPT,
) -> Tuple[bool, str]:
    """Send a minimal request to the Qwen (DashScope) compatible endpoint."""
    client_cls = _get_general_openai_client_class()
    client = client_cls(api_key=api_key, base_url=base_url)
    error_cls = _get_openai_error_class()
    try:
        completion = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": "You are a connectivity probe."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=16,
        )
        message = completion.choices[0].message.content if completion.choices else ""
        return True, message or "Received empty response"
    except Exception as err:
        if isinstance(err, error_cls):
            return False, f"OpenAIError: {err}"
        return False, f"Unexpected error: {err}"


def _load_env_pairs(path: Path) -> Dict[str, str]:
    if not path.exists():
        return {}

    env: Dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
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
        env[key] = value
    return env


def _project_root() -> Path:
    # src/kblam/models -> project root is four levels up
    return Path(__file__).resolve().parents[3]


def _combined_env(extra_pairs: Dict[str, str]) -> Dict[str, str]:
    merged: Dict[str, str] = dict(os.environ)
    for key, value in extra_pairs.items():
        merged[key] = value
        upper_key = key.upper()
        if upper_key not in merged:
            merged[upper_key] = value
    return merged


def _lookup(env: Dict[str, str], keys: Iterable[str], default: str | None = None) -> str | None:
    for key in keys:
        if key in env:
            return env[key]
    return default


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    env_path = _project_root() / ENV_FILENAME
    file_env = _load_env_pairs(env_path)
    merged_env = _combined_env(file_env)

    parser = argparse.ArgumentParser(description="Verify Azure OpenAI deployment")
    parser.add_argument(
        "--provider",
        dest="provider",
        choices=("azure", "qwen"),
        default=_lookup(
            merged_env,
            ("LLM_PROVIDER", "llm_provider", "PROVIDER", "provider"),
            "azure",
        ),
        help="Target provider to probe (azure or qwen)",
    )
    parser.add_argument(
        "--api-key",
        dest="api_key",
        default=_lookup(
            merged_env,
            (
                "OPENAI_API_KEY",
                "API_KEY",
                "AZURE_OPENAI_API_KEY",
                "openai_api_key",
                "api_key",
            ),
        ),
    )
    parser.add_argument(
        "--dashscope-api-key",
        dest="dashscope_api_key",
        default=_lookup(
            merged_env,
            ("DASHSCOPE_API_KEY", "dashscope_api_key"),
        ),
        help="API key used for DashScope compatible endpoints",
    )
    parser.add_argument(
        "--endpoint",
        dest="endpoint",
        default=_lookup(
            merged_env,
            (
                "AZURE_OPENAI_ENDPOINT",
                "azure_openai_endpoint",
                "OPENAI_API_BASE",
            ),
        ),
        help="Azure OpenAI endpoint URL (e.g. https://example.openai.azure.com/)",
    )
    parser.add_argument(
        "--base-url",
        dest="base_url",
        default=_lookup(
            merged_env,
            ("DASHSCOPE_BASE_URL", "dashscope_base_url", "BASE_URL", "base_url"),
            DEFAULT_DASHSCOPE_BASE_URL,
        ),
        help="DashScope compatible base URL",
    )
    parser.add_argument(
        "--deployment",
        dest="deployment_name",
        default=_lookup(
            merged_env,
            (
                "AZURE_OPENAI_DEPLOYMENT",
                "azure_openai_deployment",
                "AZURE_OPENAI_DEPLOYMENT_NAME",
                "deployment_name",
            ),
        ),
        help="Deployment name or model identifier registered in Azure OpenAI",
    )
    parser.add_argument(
        "--model",
        dest="model_name",
        default=_lookup(
            merged_env,
            (
                "QWEN_MODEL",
                "qwen_model",
                "MODEL_NAME",
                "model_name",
                "MODEL",
                "model",
            ),
        ),
        help="Model name used for non-Azure providers (e.g. qwen-plus)",
    )
    parser.add_argument(
        "--prompt",
        dest="prompt",
        default=_lookup(
            merged_env,
            ("AZURE_OPENAI_PROBE_PROMPT", "azure_openai_probe_prompt"),
            DEFAULT_PROMPT,
        ),
        help="Optional prompt to send when probing the model",
    )
    parser.add_argument(
        "--api-version",
        dest="api_version",
        default=_lookup(
            merged_env,
            ("AZURE_OPENAI_API_VERSION", "azure_openai_api_version"),
            DEFAULT_API_VERSION,
        ),
        help="Azure OpenAI API version to use",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    provider = args.provider
    if provider == "azure":
        if not args.api_key or not args.endpoint or not args.deployment_name:
            sys.stderr.write("Missing required credentials: api_key, endpoint, deployment\n")
            return 2
        ok, message = ping_azure(
            api_key=args.api_key,
            endpoint=args.endpoint,
            deployment_name=args.deployment_name,
            prompt=args.prompt,
            api_version=args.api_version,
        )
    else:
        dashscope_key = args.dashscope_api_key or args.api_key
        model_name = args.model_name or args.deployment_name
        if not dashscope_key or not model_name:
            sys.stderr.write("Missing required credentials: dashscope_api_key, model_name\n")
            return 2
        ok, message = ping_qwen(
            api_key=dashscope_key,
            base_url=args.base_url,
            model_name=model_name,
            prompt=args.prompt,
        )

    payload: dict[str, Any] = {"ok": ok, "message": message, "provider": provider}
    print(json.dumps(payload, ensure_ascii=True))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
