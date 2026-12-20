"""On-premises cognitive layer for the public ModSense sample.

The vision stages produce tracks and labels. This layer turns a short lesson
prompt into a child-length sentence and a local illustration keyword. The
call goes only to Ollama on 127.0.0.1:11434. The default tag is gemma3:4b.
phi4 is the other accepted family. A remote host is refused, and a down
model falls back to the on-disk lesson sentence.

This module does not score violence, falls, or weapons. Those decisions stay
on the detector slots and the kinematic rule in fall_rule.py.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

DEFAULT_OLLAMA_MODEL = "gemma3:4b"
_OLLAMA_MODELS = frozenset({"gemma", "gemma2", "gemma3", "phi4", "phi4-mini"})
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
LAYER1_TOOLS = frozenset({"whiteboard", "quiz", "mind-map", "vocabulary", "diagram"})
OLLAMA_TAGS_URL = "http://127.0.0.1:11434/api/tags"
OLLAMA_GENERATE_URL = "http://127.0.0.1:11434/api/generate"

OLLAMA_SYSTEM = (
    "You are the on-premises teaching assistant for a Hong Kong primary school. "
    "Reply with one JSON object and nothing else. "
    "Required keys: text_content and visual_instruction. "
    "text_content is one simple sentence for children and must stay under 20 words. "
    "visual_instruction is an object with model or illustration set to a local asset "
    "keyword: sunflower_growth, food_chain_arrows, quiz_stars, mind_tree, vocab_card, "
    "geometry_glow, or whiteboard_spark. "
    "Do not use names, web links, or anything stored off this computer."
)

_TOOL_ASSET = {
    "whiteboard": "whiteboard_spark",
    "quiz": "quiz_stars",
    "mind-map": "mind_tree",
    "vocabulary": "vocab_card",
    "diagram": "geometry_glow",
}

_DEFAULT_TEXT = {
    "whiteboard": "Draw a bright sun, then a small sprout under it.",
    "quiz": "Tap the colourful tile that matches the question.",
    "mind-map": "A seed grows roots, a stem, and one flower.",
    "vocabulary": "Tap a word to see what it means.",
    "diagram": "Your sketch snaps into a clean glowing shape.",
}


def ollama_model() -> str:
    """Local weight tag. Defaults to gemma3:4b; set MODSENSE_OLLAMA_MODEL=phi4 to switch."""
    raw = os.environ.get("MODSENSE_OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL).strip()
    base = raw.split(":", 1)[0].lower()
    if base not in _OLLAMA_MODELS:
        return DEFAULT_OLLAMA_MODEL
    return raw


def ollama_generate_url() -> str | None:
    """Pin the cognitive call to 127.0.0.1:11434. A non-loopback host is refused."""
    host = os.environ.get("MODSENSE_OLLAMA_HOST", "127.0.0.1").strip().lower().strip("[]")
    if host not in _LOOPBACK_HOSTS:
        return None
    return OLLAMA_GENERATE_URL


def local_pair(tool: str, prompt: str = "") -> dict[str, Any]:
    """Return the on-disk lesson pair. This function does not open a socket."""
    tool_name = tool if tool in LAYER1_TOOLS else "whiteboard"
    text = _DEFAULT_TEXT[tool_name]
    if prompt.strip() and tool_name == "vocabulary":
        text = "Tap a word to see what it means."
    return {
        "source": "local",
        "tool": tool_name,
        "text_content": text,
        "asset": _TOOL_ASSET[tool_name],
    }


def probe_ollama(timeout_sec: float = 2.0) -> dict[str, Any]:
    """Ask the loopback Ollama daemon which tags are installed."""
    model = ollama_model()
    url = ollama_generate_url()
    report: dict[str, Any] = {
        "reachable": False,
        "host": url or "refused-non-loopback",
        "model": model,
        "default_model": DEFAULT_OLLAMA_MODEL,
        "installed": [],
        "model_present": False,
    }
    if url is None:
        return report
    request = urllib.request.Request(OLLAMA_TAGS_URL, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout_sec) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return report
    names: list[str] = []
    models = payload.get("models") if isinstance(payload, dict) else None
    if isinstance(models, list):
        for item in models:
            if isinstance(item, dict) and isinstance(item.get("name"), str):
                names.append(item["name"])
    report["reachable"] = True
    report["installed"] = names
    report["model_present"] = any(name == model or name.startswith(model) for name in names)
    return report


def _parse_lesson(raw: str, tool: str, prompt: str) -> dict[str, Any]:
    fallback = local_pair(tool, prompt)
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return fallback
    if not isinstance(payload, dict):
        return fallback
    text = payload.get("text_content")
    if not isinstance(text, str) or not text.strip():
        return fallback
    words = text.strip().split()
    if len(words) >= 20:
        text = " ".join(words[:19])
    visual = payload.get("visual_instruction")
    asset = fallback["asset"]
    if isinstance(visual, dict):
        keyword = visual.get("model") or visual.get("illustration")
        if isinstance(keyword, str) and keyword in _TOOL_ASSET.values():
            asset = keyword
    return {
        "source": "ollama",
        "tool": fallback["tool"],
        "text_content": text.strip(),
        "asset": asset,
    }


def synthesize_lesson(
    tool: str,
    prompt: str = "",
    timeout_sec: float = 45.0,
) -> dict[str, Any]:
    """Return a lesson pair from Ollama, or the local pair when it cannot answer."""
    tool_name = tool if tool in LAYER1_TOOLS else "whiteboard"
    url = ollama_generate_url()
    if url is None:
        return local_pair(tool_name, prompt)
    body = {
        "model": ollama_model(),
        "system": OLLAMA_SYSTEM,
        "prompt": f"Tool: {tool_name}. Prompt: {prompt.strip() or 'classroom lesson'}",
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.2, "num_predict": 220},
    }
    data = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_sec) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return local_pair(tool_name, prompt)
    raw = ""
    if isinstance(payload, dict) and isinstance(payload.get("response"), str):
        raw = payload["response"]
    return _parse_lesson(raw, tool_name, prompt)
