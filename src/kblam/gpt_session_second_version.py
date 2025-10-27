"""
Local language model session for KBLaM.

This module defines a ``LocalGPT`` class that wraps a locally hosted
language model served via an Ollama API.  It provides simple chat
functionality used by the synthetic data generation pipeline.  If
available, the API's ``/api/chat`` endpoint will be used for
multi‑turn dialogue.  When ``/api/chat`` is unavailable (returns a
HTTP 404), the class automatically falls back to the simpler
``/api/generate`` endpoint by converting the list of messages into a
single prompt string.

Parameters
----------
model_name : str
    Name of the model served by Ollama.  Examples include
    ``"qwen3:8b"`` or ``"gamma3:4b"``.  This name must correspond
    exactly to a model that has been pulled/loaded into Ollama.
endpoint_url : str, optional
    Base URL of the Ollama service.  Defaults to ``"http://localhost:11434"``.
system_msg : str, optional
    System message to prepend to all prompts for ``generate_response``.
max_retries : int, optional
    Number of retry attempts when the request fails.  Defaults to 3.
temperature, max_tokens, top_p, frequency_penalty, presence_penalty :
    Sampling parameters forwarded to the Ollama API.

This class does *not* provide embedding functionality; the
``generate_embedding`` method returns ``None`` and should be
implemented elsewhere if needed.
"""

from __future__ import annotations

import requests
from typing import List, Optional, Dict, Any


class LocalGPT:
    def __init__(
        self,
        model_name: str,
        endpoint_url: str = "http://localhost:11434",
        system_msg: str = "You are an AI assistant.",
        max_retries: int = 3,
        temperature: float = 1.0,
        max_tokens: int = 4096,
        top_p: float = 0.95,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        seed: Optional[int] = None,
    ) -> None:
        self.model_name = model_name
        self.endpoint_url = endpoint_url.rstrip("/")
        self.system_msg = system_msg
        self.max_retries = max_retries
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.top_p = top_p
        self.frequency_penalty = frequency_penalty
        self.presence_penalty = presence_penalty
        self.seed = seed

    def set_seed(self, seed: int) -> None:
        """Set the random seed for deterministic behaviour."""
        self.seed = seed

    def _format_messages_as_prompt(self, messages: List[Dict[str, str]]) -> str:
        """Flatten a list of chat messages into a single prompt string.

        When falling back to the ``/api/generate`` endpoint we need a
        single string prompt.  This helper concatenates the contents of
        each message separated by newlines.  Roles are ignored in the
        flattened prompt.
        """
        return "\n".join(m.get("content", "") for m in messages)

    def api_call_chat(self, messages: List[Dict[str, str]]) -> Optional[str]:
        """Send a chat completion request to the local LLM.

        This method first attempts to use the Ollama ``/api/chat``
        endpoint, which supports multi‑turn chat.  If that endpoint
        returns a 404 Not Found, indicating chat is not supported by
        the running Ollama instance, it falls back through several
        alternative endpoints.  The fallbacks include the
        ``/api/generate`` path with a flattened prompt and sampling
        options, a version without the ``options`` field (to support
        older servers), and finally the root ``/generate`` path used
        by some variants.  If all attempts fail after the configured
        number of retries, the last encountered exception is raised.

        Parameters
        ----------
        messages : list of dict
            A list of dictionaries with keys ``"role"`` and
            ``"content"`` representing the chat history.  The
            ``system`` role is optional.

        Returns
        -------
        Optional[str]
            The assistant's reply as a string, or ``None`` if the
            request failed after all retries.
        """
        last_exception: Optional[Exception] = None
        # Prepare the common options payload
        options = {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "frequency_penalty": self.frequency_penalty,
            "presence_penalty": self.presence_penalty,
        }
        # Flatten prompt for generate fallbacks
        flat_prompt: str = self._format_messages_as_prompt(messages)
        for _ in range(self.max_retries):
            try:
                # Attempt multi-turn chat first
                chat_payload = {
                    "model": self.model_name,
                    "messages": messages,
                    "options": options,
                    "stream": False,
                }
                resp = requests.post(
                    f"{self.endpoint_url}/api/chat",
                    json=chat_payload,
                    timeout=120,
                )
                if resp.status_code == 404:
                    # First fallback: /api/generate with options
                    gen_payload = {
                        "model": self.model_name,
                        "prompt": flat_prompt,
                        "options": options,
                        "stream": False,
                    }
                    resp = requests.post(
                        f"{self.endpoint_url}/api/generate",
                        json=gen_payload,
                        timeout=120,
                    )
                    if resp.status_code == 404:
                        # Second fallback: /api/generate without options
                        gen_payload_min = {
                            "model": self.model_name,
                            "prompt": flat_prompt,
                            "stream": False,
                        }
                        resp = requests.post(
                            f"{self.endpoint_url}/api/generate",
                            json=gen_payload_min,
                            timeout=120,
                        )
                        if resp.status_code == 404:
                            # Third fallback: root /generate (older servers)
                            resp = requests.post(
                                f"{self.endpoint_url}/generate",
                                json=gen_payload_min,
                                timeout=120,
                            )
                # At this point we have a response; check for errors
                resp.raise_for_status()
                data = resp.json()
                if isinstance(data, dict):
                    # Newer chat API response
                    if "message" in data and isinstance(data["message"], dict):
                        content = data["message"].get("content")
                        if content is not None:
                            return content
                    # Generate API response
                    if "response" in data:
                        content = data.get("response")
                        if content is not None:
                            return content
                # Unexpected format; set last_exception and retry
                last_exception = RuntimeError(f"Unexpected response format: {data}")
                continue
            except Exception as e:
                last_exception = e
                continue
        # After retries, raise the last exception if present
        if last_exception:
            raise RuntimeError(f"LocalGPT error: {last_exception}")
        return None

    def generate_response(self, prompt: str) -> Optional[str]:
        """Generate a single response to a user prompt.

        Constructs a minimal message list with the system and user
        prompts and delegates to ``api_call_chat``.  The system
        message is taken from ``self.system_msg``.

        Parameters
        ----------
        prompt : str
            The user input to send to the model.

        Returns
        -------
        Optional[str]
            The assistant's reply, or ``None`` if the request fails.
        """
        messages = [
            {"role": "system", "content": self.system_msg},
            {"role": "user", "content": prompt},
        ]
        return self.api_call_chat(messages)

    def generate_embedding(self, text: str) -> Optional[list[float]]:
        """Return an embedding for the given text (unsupported).

        The local Ollama API currently does not support embedding
        generation; this method therefore always returns ``None``.

        Parameters
        ----------
        text : str
            The text to embed (ignored).

        Returns
        -------
        None
        """
        return None
