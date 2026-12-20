import time
from openai import OpenAI

# Connect to your running muse-inference server (use 127.0.0.1 locally)
client = OpenAI(base_url="http://127.0.0.1:1234/v1", api_key="null")

model_id: str = client.models.list().data[0].id
print(f"Using model: {model_id}")
print("Type 'exit' or 'quit' to stop, or 'reset' to clear conversation history.\n")

SYSTEM_PROMPT = (
    "You are a senior systems engineer. Provide exhaustive, deeply "
    "detailed explanations with concrete examples and code snippets. "
    "Do not summarize or skip sections."
)

messages: list[dict[str, str]] = [
    {"role": "system", "content": SYSTEM_PROMPT},
]


def ask_and_benchmark(user_prompt: str, reasoning_effort: str = "high") -> None:
    messages.append({"role": "user", "content": user_prompt})

    start_time = time.perf_counter()
    first_token_time: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning_chars = 0
    content_chars = 0
    streamed_chunks = 0
    in_reasoning = False
    answer_parts: list[str] = []

    stream = client.chat.completions.create(
        model=model_id,
        messages=messages,
        reasoning_effort=reasoning_effort,  # low | medium | high | xhigh
        max_tokens=16384,
        stream=True,
        stream_options={"include_usage": True},
    )

    for chunk in stream:
        now = time.perf_counter()

        if getattr(chunk, "usage", None) is not None:
            prompt_tokens = chunk.usage.prompt_tokens
            completion_tokens = chunk.usage.completion_tokens

        if not chunk.choices:
            continue

        delta = chunk.choices[0].delta
        reasoning: str | None = getattr(delta, "reasoning_content", None)
        content: str | None = delta.content

        if reasoning or content:
            if first_token_time is None:
                first_token_time = now
            streamed_chunks += 1

        if reasoning:
            if not in_reasoning:
                print("[Reasoning]\n", end="", flush=True)
                in_reasoning = True
            print(reasoning, end="", flush=True)
            reasoning_chars += len(reasoning)

        if content:
            if in_reasoning:
                print("\n\n[Answer]\n", end="", flush=True)
                in_reasoning = False
            print(content, end="", flush=True)
            answer_parts.append(content)
            content_chars += len(content)

    end_time = time.perf_counter()

    # Save assistant reply so follow-up questions keep full context
    messages.append({"role": "assistant", "content": "".join(answer_parts)})

    total_time = end_time - start_time
    ttft = (first_token_time - start_time) if first_token_time is not None else 0.0
    decode_time = (end_time - first_token_time) if first_token_time is not None else 0.0

    if completion_tokens is not None:
        out_tokens = completion_tokens
        count_source = "server usage"
    else:
        out_tokens = max(streamed_chunks, (reasoning_chars + content_chars) // 4)
        count_source = "estimated (~4 chars/tok)"

    decode_tps = out_tokens / decode_time if decode_time > 0 else 0.0
    e2e_tps = out_tokens / total_time if total_time > 0 else 0.0

    print("\n\n" + "=" * 60)
    print("BENCHMARK SUMMARY")
    print("=" * 60)
    print(f"TTFT              : {ttft:.3f} s ({ttft * 1000:.1f} ms)")
    print(f"Decode time       : {decode_time:.3f} s")
    print(f"Total time        : {total_time:.3f} s")
    if prompt_tokens is not None:
        print(f"Prompt tokens     : {prompt_tokens}")
    print(f"Output tokens     : {out_tokens} ({count_source})")
    print(f"  - Reasoning len : {reasoning_chars:,} chars")
    print(f"  - Answer len    : {content_chars:,} chars")
    print(f"Decode throughput : {decode_tps:.2f} tok/s")
    print(f"E2E throughput    : {e2e_tps:.2f} tok/s")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    while True:
        try:
            prompt = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not prompt:
            continue
        if prompt.lower() in {"exit", "quit"}:
            break
        if prompt.lower() == "reset":
            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            print("[History cleared]\n")
            continue

        ask_and_benchmark(prompt, reasoning_effort="high")