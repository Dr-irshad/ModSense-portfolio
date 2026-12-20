"""Show the on-premises Ollama lesson path.

Run from the repository root:

    python cognitive_demo.py --probe
    python cognitive_demo.py --tool quiz --prompt "plants need light"

The model tag is gemma3:4b unless MODSENSE_OLLAMA_MODEL selects another
accepted Gemma or Phi-4 tag. The call stays on 127.0.0.1. If Ollama is
not running, the command still prints the local lesson pair and marks
the source as local.
"""

from __future__ import annotations

import argparse
import json

from cognitive_runtime import LAYER1_TOOLS, probe_ollama, synthesize_lesson


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Probe the local Ollama lesson model")
    parser.add_argument("--probe", action="store_true", help="Check 127.0.0.1:11434 and print the configured tag")
    parser.add_argument("--tool", default="whiteboard", choices=sorted(LAYER1_TOOLS))
    parser.add_argument("--prompt", default="", help="Short lesson prompt sent to the local model")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = probe_ollama()
    print(json.dumps({"ollama": report}, indent=2))
    if args.probe and not args.prompt:
        return 0 if report["reachable"] else 2
    lesson = synthesize_lesson(args.tool, args.prompt)
    public = {
        "source": lesson.get("source"),
        "tool": lesson.get("tool"),
        "text_content": lesson.get("text_content"),
        "asset": lesson.get("asset"),
        "model": report["model"],
    }
    print(json.dumps({"lesson": public}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
