# src/kblam/gpt_session.py
"""
Local language model session for KBLaM.

- If `endpoint_url` starts with "http": use REST (Ollama-style).
- Else: run a HuggingFace chat model in-process (prefers PyTorch-NPU).
"""
from __future__ import annotations
from typing import List, Optional, Dict, Tuple
import requests


class LocalGPT:
    def __init__(
        self,
        model_name: str,
        endpoint_url: str = "hf-local",
        system_msg: str = "You are an AI assistant.",
        max_retries: int = 3,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        top_p: float = 0.95,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        seed: Optional[int] = None,
    ) -> None:
        self.model_name = model_name
        self.endpoint_url = (endpoint_url or "").strip()
        self.system_msg = system_msg
        self.max_retries = max_retries
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.top_p = top_p
        self.frequency_penalty = frequency_penalty
        self.presence_penalty = presence_penalty
        self.seed = seed

        # mode: "rest" when endpoint is http(s); otherwise "hf"
        self._mode = "rest" if self.endpoint_url.lower().startswith("http") else "hf"
        # lazy-inited tuple for HF backend: (tokenizer, model, device, eos_id, pad_id)
        self._hf: Optional[Tuple] = None

    # --------------------------- utility ---------------------------
    def set_seed(self, seed: Optional[int]) -> None:
        """Set seeds for reproducibility."""
        self.seed = seed
        if seed is None:
            return
        try:
            import torch, random, numpy as np
            torch.manual_seed(seed)
            random.seed(seed)
            np.random.seed(seed)
            if self._hf is not None:
                # ensure model is in eval mode for deterministic dropout/etc.
                _, model, _, _, _ = self._hf
                try:
                    model.eval()
                except Exception:
                    pass
        except Exception:
            pass

    # --------------------------- HF‑local backend ---------------------------
    def _hf_lazy_init(self) -> None:
        if self._hf is not None:
            return
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM

        # prefer NPU -> CUDA -> CPU
        device = None
        try:
            import torch_npu  # noqa: F401
            if hasattr(torch, "npu") and torch.npu.is_available():
                device = torch.device("npu")
        except Exception:
            device = None
        if device is None:
            device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

        tok = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16 if device.type in ("cuda", "npu") else None,
            trust_remote_code=True,
        )
        model.to(device).eval()

        self._hf = (tok, model, device, tok.eos_token_id, tok.pad_token_id)

        if self.seed is not None:
            try:
                import random, numpy as np
                torch.manual_seed(self.seed); random.seed(self.seed); np.random.seed(self.seed)
            except Exception:
                pass

    def _hf_apply_chat_template(self, messages: List[Dict[str, str]]) -> str:
        tok, *_ = self._hf  # type: ignore
        try:
            return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            # fallback: simple stitched prompt
            parts = []
            for m in messages:
                parts.append(f"[{m.get('role','user').upper()}] {m.get('content','')}")
            parts.append("[ASSISTANT] ")
            return "\n".join(parts)

    def _hf_generate(self, messages: List[Dict[str, str]]) -> Optional[str]:
        tok, model, device, eos_id, pad_id = self._hf  # type: ignore
        prompt = self._hf_apply_chat_template(messages)
        inputs = tok(prompt, return_tensors="pt")
        # move to device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        # sampling only when temperature > 0
        do_sample = bool(self.temperature and float(self.temperature) > 0.0)
        gen_kwargs = {
            "max_new_tokens": int(self.max_tokens or 256),
            "do_sample": do_sample,
            "eos_token_id": eos_id,
            "pad_token_id": pad_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = float(self.temperature or 1.0)
            gen_kwargs["top_p"] = float(self.top_p or 1.0)

        # optional seed (transformers needs a global set_seed; we keep it best-effort)
        try:
            if self.seed is not None:
                from transformers import set_seed
                set_seed(int(self.seed))
        except Exception:
            pass

        out = model.generate(**inputs, **gen_kwargs)

        # Only decode the generated continuation
        prompt_len = inputs["input_ids"].shape[1]
        text = tok.decode(out[0][prompt_len:], skip_special_tokens=True)
        return text.strip()

    # --------------------------- REST backend ---------------------------
    def _flatten_messages(self, messages: List[Dict[str, str]]) -> str:
        return "\n".join(m.get("content", "") for m in messages)

    def _rest_chat(self, messages: List[Dict[str, str]]) -> Optional[str]:
        import time
        last_err: Optional[Exception] = None
        base = self.endpoint_url.rstrip('/')
        for _ in range(self.max_retries):
            try:
                payload = {
                    "model": self.model_name,
                    "messages": messages if messages else [{"role": "user", "content": ""}],
                    "stream": False,
                    "options": {
                        "temperature": float(self.temperature or 0.0),
                        "top_p": float(self.top_p or 1.0),
                        "seed": self.seed,
                        "num_predict": int(self.max_tokens or 256),
                    },
                }
                # Prefer /api/chat (Ollama new)
                resp = requests.post(f"{base}/api/chat", json=payload, timeout=120)
                if resp.status_code == 404:
                    # Fallback to /api/generate (flatten chat)
                    flat = self._flatten_messages(messages)
                    gen_payload = {
                        "model": self.model_name,
                        "prompt": flat,
                        "stream": False,
                        "options": payload["options"],
                    }
                    resp = requests.post(f"{base}/api/generate", json=gen_payload, timeout=120)
                    if resp.status_code == 404:
                        # Some older servers don't support 'options'
                        resp = requests.post(
                            f"{base}/api/generate",
                            json={k: v for k, v in gen_payload.items() if k != "options"},
                            timeout=120,
                        )

                resp.raise_for_status()
                data = resp.json()

                # Normalize common shapes
                if isinstance(data, dict):
                    if "message" in data and isinstance(data["message"], dict):
                        c = data["message"].get("content")
                        if c is not None:
                            return c
                    if "response" in data and data.get("response") is not None:
                        return data["response"]

                if isinstance(data, list) and data:
                    last = data[-1]
                    if isinstance(last, dict) and "message" in last and isinstance(last["message"], dict):
                        c = last["message"].get("content")
                        if c is not None:
                            return c

                return None
            except Exception as e:
                last_err = e
                time.sleep(1.0)
        if last_err:
            raise last_err
        return None

    # --------------------------- Public API ---------------------------
    def api_call_chat(self, messages: List[Dict[str, str]]) -> Optional[str]:
        if self._mode == "hf":
            self._hf_lazy_init()
            return self._hf_generate(messages)
        return self._rest_chat(messages)

    def generate_response(self, prompt: str) -> Optional[str]:
        """Build messages (system+user) and route to HF or REST."""
        messages = [
            {"role": "system", "content": self.system_msg or ""},
            {"role": "user", "content": prompt},
        ]
        return self.api_call_chat(messages)

    def generate_embedding(self, text: str) -> None:
        return None
