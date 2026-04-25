#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Interactive chat for a GGUF model via llama-cpp-python.")
    p.add_argument("--model", default=None, help="Path to GGUF model; falls back to env CHAT_MODEL or LLM_WEIGHTS")
    p.add_argument("--n-ctx", type=int, default=4096, help="Context length")
    p.add_argument("--n-gpu-layers", type=int, default=0, help="GPU layers offloaded by llama.cpp")
    p.add_argument("--temp", type=float, default=0.7, help="Sampling temperature")
    p.add_argument("--top-p", type=float, default=0.9, help="Top-p")
    p.add_argument("--max-tokens", type=int, default=512, help="Max generated tokens per turn")
    p.add_argument(
        "--system",
        default="You are a helpful assistant.",
        help="System prompt",
    )
    return p.parse_args()


def resolve_model_path(arg_model: str | None) -> str:
    if arg_model:
        return arg_model
    for key in ("CHAT_MODEL", "LLM_WEIGHTS", "MODEL_PATH"):
        value = os.environ.get(key)
        if value:
            return value
    raise RuntimeError("Model path is missing. Use --model or set CHAT_MODEL/LLM_WEIGHTS.")


def main() -> None:
    args = parse_args()
    model_path = resolve_model_path(args.model)

    try:
        from llama_cpp import Llama
    except Exception as exc:
        raise RuntimeError("Please install llama-cpp-python first.") from exc

    llm = Llama(
        model_path=model_path,
        n_ctx=args.n_ctx,
        n_gpu_layers=args.n_gpu_layers,
        verbose=False,
    )

    messages = [{"role": "system", "content": args.system}]
    print("Chat started. Type /exit to quit, /reset to clear history.")

    while True:
        user = input("\nUser> ").strip()
        if not user:
            continue
        if user == "/exit":
            print("Bye.")
            break
        if user == "/reset":
            messages = [{"role": "system", "content": args.system}]
            print("History reset.")
            continue

        messages.append({"role": "user", "content": user})
        result = llm.create_chat_completion(
            messages=messages,
            temperature=args.temp,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
        )
        answer = result["choices"][0]["message"]["content"]
        print(f"Assistant> {answer}")
        messages.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
