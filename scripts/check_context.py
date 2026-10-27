"""Check that a long prompt keeps its beginning.

Ollama truncates a prompt to num_ctx, dropping the oldest tokens, so a marker at
the start of a long prompt disappears with no error and no warning. This sends a
prompt longer than ollama's default context and asks for the marker back.

    conda run -n qmul python scripts/check_context.py \
        --model ollama/qwen2.5:7b --api-base http://localhost:11434

Exits non-zero if the marker is lost, which means num_ctx is too small.
"""
import argparse
import sys

from ash.llm_providers import LLMConfig, make_provider

MARKER = "ZEBRAQUARTZ"
FILLER = ("The kitchen inventory lists onions, tomatoes, and a copper pot on the "
          "second shelf beside the window. ")


def build_prompt(repeats: int) -> str:
    return (f"The secret marker is {MARKER}.\n\n{FILLER * repeats}\n"
            "Question: what is the secret marker stated at the very beginning? "
            "Reply with the marker only.")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check that a long prompt keeps its beginning.")
    parser.add_argument("--model", default="ollama/qwen2.5:7b")
    parser.add_argument("--api-base", default="http://localhost:11434")
    parser.add_argument("--num-ctx", type=int, default=8192)
    parser.add_argument("--repeats", type=int, default=220,
                        help="filler repeats; 220 is about 4400 tokens")
    args = parser.parse_args()

    provider = make_provider(LLMConfig(model=args.model, api_base=args.api_base,
                                       num_ctx=args.num_ctx))
    messages = [{"role": "user", "content": build_prompt(args.repeats)}]
    tokens = provider.prompt_tokens(messages)
    reply = provider.chat(messages)
    kept = MARKER in reply.upper()

    print(f"num_ctx {args.num_ctx} | prompt {tokens} tokens | marker kept: {kept}")
    print(f"reply: {reply.strip()[:120]!r}")
    if not kept:
        print(f"FAIL: the start of the prompt was cut. Raise num_ctx above {tokens}.")
        return 1
    print("PASS: the start of a long prompt survives")
    return 0


if __name__ == "__main__":
    sys.exit(main())
