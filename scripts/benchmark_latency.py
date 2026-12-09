"""Compare direct LLM latency with the stages of a RAG request."""

import argparse
import asyncio
from time import perf_counter

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_client import LLMAPIError, LLMConfigurationError, generate_response


async def measure_llm(label: str, messages: list[dict]) -> None:
    started = perf_counter()
    try:
        answer = await generate_response(messages)
    except LLMConfigurationError:
        outcome = "konfigurasi LLM tidak valid"
    except LLMAPIError as error:
        cause = error.__cause__
        response = getattr(cause, "response", None)
        outcome = (
            f"HTTP {response.status_code}" if response is not None
            else type(cause).__name__
        )
    else:
        outcome = f"berhasil, jawaban {len(answer)} karakter"
    print(f"{label}: {perf_counter() - started:.3f} s ({outcome})", flush=True)


async def benchmark(question: str, repeats: int) -> None:
    direct = [{"role": "user", "content": question}]
    await measure_llm("LLM langsung", direct)

    started = perf_counter()
    from chat_service import SYSTEM_PROMPT, build_context, build_user_prompt, retrieve

    print(f"Impor modul RAG: {perf_counter() - started:.3f} s", flush=True)
    for run in range(1, repeats + 1):
        started = perf_counter()
        records = await asyncio.to_thread(retrieve, question)
        print(
            f"Retrieval #{run}: {perf_counter() - started:.3f} s "
            f"({len(records)} dokumen)",
            flush=True,
        )

    started = perf_counter()
    context = build_context(records)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(question, context)},
    ]
    prompt_size = sum(len(message["content"]) for message in messages)
    print(
        f"Siapkan prompt: {perf_counter() - started:.3f} s "
        f"({prompt_size} karakter, konteks {len(context)} karakter)",
        flush=True,
    )
    await measure_llm("LLM dengan prompt RAG", messages)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", help="Pertanyaan publik untuk pengujian")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1 or not args.question.strip():
        parser.error("Masukkan pertanyaan dan minimal satu pengulangan.")
    asyncio.run(benchmark(args.question, args.repeats))
