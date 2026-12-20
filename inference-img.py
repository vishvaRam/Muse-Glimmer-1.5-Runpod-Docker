import base64
import mimetypes
import time
from pathlib import Path

from openai import OpenAI

# Config
IMAGE_PATH = Path("Tamil.png")  # <-- update this
OUTPUT_MD_PATH = IMAGE_PATH.with_suffix(".md")
BASE_URL = "http://127.0.0.1:1234/v1"


def encode_image_to_data_url(image_path: Path) -> str:
    raw_bytes = image_path.read_bytes()

    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        mime_type = "image/png"
    elif raw_bytes.startswith(b"\xff\xd8\xff"):
        mime_type = "image/jpeg"
    elif raw_bytes.startswith(b"RIFF") and raw_bytes[8:12] == b"WEBP":
        mime_type = "image/webp"
    elif raw_bytes.startswith((b"GIF87a", b"GIF89a")):
        mime_type = "image/gif"
    else:
        mime_type, _ = mimetypes.guess_type(image_path.name)
        mime_type = mime_type or "image/png"

    b64_data = base64.b64encode(raw_bytes).decode("utf-8")
    return f"data:{mime_type};base64,{b64_data}"


def main() -> None:
    if not IMAGE_PATH.exists():
        raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

    image_data_url = encode_image_to_data_url(IMAGE_PATH)

    client = OpenAI(base_url=BASE_URL, api_key="null")
    model_id: str = client.models.list().data[0].id
    print(f"Using model : {model_id}")
    print(f"Input image : {IMAGE_PATH}")
    print(f"Output MD   : {OUTPUT_MD_PATH}\n")

    messages: list[dict[str, object]] = [
        {
            "role": "system",
            "content": (
                "You are a precise multilingual OCR engine. "
                "Transcribe ALL visible text from the image exactly as it appears "
                "in its original language(s) and script(s). "
                "Do not translate to English. "
                "Format the output as clean Markdown, preserving headings, lists, "
                "tables, bold/italic emphasis, and reading order. "
                "Return only the transcribed Markdown without extra commentary."
            ),
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": image_data_url},
                },
                {
                    "type": "text",
                    "text": (
                        "Perform exact multilingual OCR on this image and output "
                        "the result in clean Markdown."
                    ),
                },
            ],
        },
    ]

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
        messages=messages,  # type: ignore[arg-type]
        reasoning_effort="low",  # low is fast & ideal for extraction/OCR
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
                print("\n\n[OCR Markdown]\n", end="", flush=True)
                in_reasoning = False
            print(content, end="", flush=True)
            answer_parts.append(content)
            content_chars += len(content)

    end_time = time.perf_counter()

    # Save only the OCR Markdown (excludes reasoning trace)
    markdown_output = "".join(answer_parts).strip()
    OUTPUT_MD_PATH.write_text(markdown_output, encoding="utf-8")

    # Metrics calculation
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
    print("OCR BENCHMARK SUMMARY")
    print("=" * 60)
    print(f"Model             : {model_id}")
    print(f"Saved file        : {OUTPUT_MD_PATH.resolve()}")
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
    print("=" * 60)


if __name__ == "__main__":
    main()