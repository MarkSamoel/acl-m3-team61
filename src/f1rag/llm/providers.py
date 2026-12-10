"""
providers.py - one chat() call for every compared model (brief Section 3).

Model ids are "<provider>/<model>":
  openrouter/...   OpenRouter free models (OPENROUTER_API_KEY)
  groq/...         Groq free tier (GROQ_API_KEY)  - used automatically if a key is present
  local/...        open-weight model run on this machine with transformers (no key, no quota)

Keys come only from the environment / .env. Every call returns text + latency + token counts.
Free endpoints are often busy (HTTP 429): we retry briefly, then raise LLMError, and the caller
shows "API connection error" plus the deterministic reading of the retrieved rows.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from functools import lru_cache

from f1rag.config import CACHE_DIR, env


@dataclass(frozen=True)
class ModelSpec:
    id: str
    label: str
    family: str
    size: str


MODELS: list[ModelSpec] = [
    ModelSpec("openrouter/nvidia/nemotron-3-ultra-550b-a55b:free", "NVIDIA Nemotron 3 Ultra (OpenRouter)",
              "NVIDIA Nemotron", "550B MoE (55B active)"),
    ModelSpec("local/Qwen/Qwen2.5-1.5B-Instruct", "Qwen2.5 1.5B Instruct (local)", "Alibaba Qwen", "1.5B"),
    ModelSpec("local/ibm-granite/granite-3.1-2b-instruct", "IBM Granite 3.1 2B Instruct (local)", "IBM Granite", "2.5B"),
    ModelSpec("openrouter/meta/muse-ember-1.1:free", "Meta Muse Ember 1.1 (OpenRouter)", "Meta", "undisclosed"),
    ModelSpec("openrouter/google/gemma-4-31b-it:free", "Google Gemma 4 31B (OpenRouter)", "Google Gemma", "31B"),
    ModelSpec("groq/llama-3.3-70b-versatile", "Llama 3.3 70B (Groq)", "Meta Llama", "70B"),
    ModelSpec("groq/llama-3.1-8b-instant", "Llama 3.1 8B (Groq)", "Meta Llama", "8B"),
]
COMPARED = [m.id for m in MODELS[:3]]          # the three models of the written evaluation

ENDPOINTS = {
    "openrouter": ("https://openrouter.ai/api/v1/chat/completions", "OPENROUTER_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1/chat/completions", "GROQ_API_KEY"),
}


class LLMError(RuntimeError):
    pass


class QuotaExceeded(LLMError):
    pass


@dataclass
class ChatResult:
    text: str
    latency_s: float
    tokens_in: int
    tokens_out: int
    tokens_estimated: bool = False
    cached: bool = False


def available_models() -> list[ModelSpec]:
    """Models usable on this machine right now (key present or local)."""
    out = []
    for m in MODELS:
        prov = m.id.split("/", 1)[0]
        if prov == "local" or env(ENDPOINTS[prov][1]):
            out.append(m)
    return out


def label(model_id: str) -> str:
    return next((m.label for m in MODELS if m.id == model_id), model_id)


def _estimate_tokens(text: str) -> int:
    return max(1, round(len(text) / 4))


# ------------------------------------------------------------------ remote (OpenAI-compatible)
def _remote(provider: str, model: str, messages, max_tokens: int, temperature: float) -> ChatResult:
    url, key_name = ENDPOINTS[provider]
    key = env(key_name)
    if not key:
        raise LLMError(f"{key_name} is not set")
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
    if provider == "openrouter":
        # several free models "think" before answering and the thinking counts against max_tokens:
        # with 700 tokens Muse Ember returned an EMPTY answer on our few-shot prompt. Low effort + a
        # larger budget fixes it; the hidden reasoning is excluded from the text.
        body["reasoning"] = {"effort": "low", "exclude": True}
        body["max_tokens"] = max(max_tokens, 2000)
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json",
               "X-Title": "F1 Graph-RAG assistant (course project)"}
    last = None
    for attempt in range(3):
        t0 = time.time()
        try:
            req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
            with urllib.request.urlopen(req, timeout=90) as r:
                data = json.load(r)
            lat = time.time() - t0
            if "error" in data:
                raise LLMError(str(data["error"])[:200])
            text = (data["choices"][0]["message"].get("content") or "").strip()
            if not text:
                raise LLMError("empty completion")
            u = data.get("usage") or {}
            est = not (u.get("prompt_tokens") and u.get("completion_tokens"))
            return ChatResult(text, lat, u.get("prompt_tokens") or _estimate_tokens(json.dumps(messages)),
                              u.get("completion_tokens") or _estimate_tokens(text), est)
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}"
            try:
                body_text = e.read().decode("utf-8", "ignore")
            except Exception:
                body_text = ""
            if e.code == 429 and "per-day" in body_text:     # daily free quota used up: do not retry
                raise QuotaExceeded(f"{provider} daily free quota reached") from e
            if e.code in (429, 500, 502, 503, 504) and attempt < 2:
                time.sleep(3 * (attempt + 1))
                continue
            raise LLMError(last) from e
        except LLMError as e:
            last = str(e)
            if attempt < 2:
                time.sleep(2)
                continue
            raise
        except Exception as e:                       # timeout, DNS, TLS ...
            raise LLMError(type(e).__name__) from e
    raise LLMError(last or "failed")


# ------------------------------------------------------------------ local (transformers)
_LOCAL_LOCK = threading.Lock()


@lru_cache(maxsize=2)
def _local_model(name: str):
    import os
    os.environ.setdefault("HF_HOME", str(CACHE_DIR / "hf"))
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    folder = CACHE_DIR / "models" / name.replace("/", "--")   # plain-folder copy (resumable curl download)
    if (folder / "config.json").exists():
        name = str(folder)
    tok = AutoTokenizer.from_pretrained(name)
    gpu = torch.cuda.is_available()          # RTX GPU: ~1-3 s per answer; CPU: ~40 s
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16 if gpu else "auto")
    model.to("cuda" if gpu else "cpu").eval()
    return tok, model


def _local(name: str, messages, max_tokens: int, temperature: float) -> ChatResult:
    import torch
    t0 = time.time()
    with _LOCAL_LOCK:                                # one generation at a time on the CPU
        try:
            tok, model = _local_model(name)
        except Exception as e:
            raise LLMError(f"local model unavailable: {type(e).__name__}") from e
        enc = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                      return_dict=True)
        ids = enc["input_ids"].to(model.device)
        with torch.no_grad():
            out = model.generate(input_ids=ids, attention_mask=enc["attention_mask"].to(model.device),
                                 max_new_tokens=min(max_tokens, 350), do_sample=False,
                                 pad_token_id=tok.eos_token_id)
    new = out[0, ids.shape[1]:]
    text = tok.decode(new, skip_special_tokens=True).strip()
    if not text:
        raise LLMError("empty completion")
    return ChatResult(text, time.time() - t0, int(ids.shape[1]), int(new.shape[0]), False)


# ------------------------------------------------------------------ public
_CACHE_FILE = CACHE_DIR / "llm_cache.jsonl"
_cache_mem: dict | None = None


def _cache_key(model_id, messages, max_tokens, temperature) -> str:
    return hashlib.sha256(json.dumps([model_id, messages, max_tokens, temperature]).encode()).hexdigest()


def _load_cache() -> dict:
    global _cache_mem
    if _cache_mem is None:
        _cache_mem = {}
        if _CACHE_FILE.exists():
            for line in _CACHE_FILE.read_text(encoding="utf-8").splitlines():
                try:
                    d = json.loads(line)
                    _cache_mem[d["key"]] = d
                except Exception:
                    pass
    return _cache_mem


def chat(model_id: str, messages: list[dict], max_tokens: int = 700, temperature: float = 0.0,
         use_cache: bool = False) -> ChatResult:
    """use_cache=True (evaluation scripts only): identical requests are answered from disk, so a
    rerun never spends free-tier quota twice. The app always calls the model live."""
    key = _cache_key(model_id, messages, max_tokens, temperature)
    if use_cache and key in _load_cache():
        d = _cache_mem[key]
        return ChatResult(d["text"], d["latency_s"], d["tokens_in"], d["tokens_out"], d["est"], cached=True)
    provider, model = model_id.split("/", 1)
    if provider == "local":
        res = _local(model, messages, max_tokens, temperature)
    elif provider in ENDPOINTS:
        res = _remote(provider, model, messages, max_tokens, temperature)
    else:
        raise LLMError(f"unknown provider {provider}")
    if use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        rec = {"key": key, "model": model_id, "text": res.text, "latency_s": res.latency_s,
               "tokens_in": res.tokens_in, "tokens_out": res.tokens_out, "est": res.tokens_estimated}
        with open(_CACHE_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        _load_cache()[key] = rec
    return res
