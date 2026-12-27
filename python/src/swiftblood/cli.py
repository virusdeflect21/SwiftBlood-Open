from __future__ import annotations

import argparse
import json
import sys

from .errors import SwiftBloodError
from .model import Model


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="swiftblood", description="Launch a .sfw model")
    ap.add_argument("model", help="path to .sfw file")
    ap.add_argument("prompt", nargs="*", help="prompt (omit for interactive chat)")
    ap.add_argument("--inspect", action="store_true", help="validate, show name/size only")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--backend", default="auto", choices=["auto", "hf", "hf-legacy", "native", "fast-native", "mock"])
    a = ap.parse_intermixed_args(argv)
    try:
        model = Model(a.model, backend=a.backend)
        if a.inspect:
            info = model.inspect()
            print(json.dumps({"name": info.name, "size_bytes": info.size_bytes, "status": info.status}, indent=2))
            return 0
        prompt = " ".join(a.prompt)
        if prompt:
            print(model.generate(prompt, max_tokens=a.max_tokens).text)
            return 0
        print("Swift Mini - /exit to quit")
        history: list[dict[str, str]] = []
        while True:
            try:
                line = input("you> ")
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            if line.strip() in ("/exit", "/quit"):
                return 0
            if line.strip():
                history.append({"role": "user", "content": line})
                reply = model.chat(history, max_tokens=a.max_tokens).text
                history.append({"role": "assistant", "content": reply})
                print("swift-mini>", reply)
    except SwiftBloodError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
