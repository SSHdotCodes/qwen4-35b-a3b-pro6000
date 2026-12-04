#!/usr/bin/env python3
"""Benchmark & fidelity verifier for Qwen4-35B-A3B-FP8 OpenAI-compatible servers."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import time
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any


REALISTIC_PROMPTS = [
    # 1. Coding (Python systems)
    (
        "Write a complete, production-ready Python implementation of a lock-free "
        "thread-safe LRU cache with TTL expiration and O(1) get/put operations, "
        "including type annotations, edge-case handling, and a thorough unittest suite."
    ),
    # 2. Math / reasoning
    (
        "Find all positive integers n such that n^3 + 2n^2 + 3n + 4 is divisible by n + 2. "
        "Show every algebraic step clearly, verify each solution, and prove no other "
        "solutions exist."
    ),
    # 3. Systems / CUDA explanation
    (
        "Explain in technical detail how FlashAttention-3 achieves high hardware utilization "
        "on Hopper/Blackwell GPUs using warp specialization, TMA asynchronous copies, "
        "WGMMA/UMMA overlapping with softmax, and FP8 block-wise quantization. Include "
        "concrete pseudocode for the producer and consumer warpgroups."
    ),
    # 4. Structured refactoring / SQL
    (
        "Design a PostgreSQL schema and query suite for a multi-tenant event ingestion "
        "and time-series analytics platform supporting 100k events/sec, partitioned by day, "
        "with materialized rollups, idempotent upserts, and retention policies."
    ),
]


def make_long_prompt(target_tokens: int, seed_id: int) -> str:
    """Create a unique, non-cached realistic long prompt of approximately target_tokens."""
    # ~4 chars per token for dense technical prose, calibrated with unique nonce
    nonce = f"BENCHMARK_RUN_{seed_id}_{time.time_ns()}\n"
    paragraphs = []
    # Mix varied realistic code/prose so MTP acceptance is realistic (not trivial repetition)
    topics = [
        "distributed consensus protocols, leader election timeouts, log compaction snapshots, and network partition recovery",
        "modern GPU memory hierarchies, L2 cache residency controls, shared memory bank conflicts, and register pressure",
        "compiler optimization passes, SSA form dominance frontiers, loop-invariant code motion, and vectorization legality",
        "database storage engines, LSM-tree write amplification, Bloom filter false positive rates, and MVCC garbage collection",
        "cryptographic primitives, authenticated encryption modes, elliptic curve scalar multiplication, and constant-time execution",
        "operating system schedulers, work-stealing queues, NUMA-aware page allocation, and io_uring submission rings",
    ]
    idx = 0
    # Roughly 3.6 chars/token for English+numbers; we also measure actual prompt_tokens from server usage
    target_chars = int(target_tokens * 3.7)
    cur_chars = len(nonce)
    while cur_chars < target_chars:
        t = topics[(idx + seed_id) % len(topics)]
        p = (
            f"Section {idx} (case {seed_id}-{idx * 7 + 3}): In evaluating {t}, "
            f"benchmark configuration #{idx * 13 + seed_id} recorded latency p50={12.4 + (idx % 17) * 0.37:.2f}ms, "
            f"p99={45.1 + (idx % 23) * 1.13:.2f}ms, throughput={8400 + (idx * 97) % 3100} ops/s, "
            f"and memory footprint={256 + (idx * 41) % 512} MiB under workload profile alpha-{idx % 19}.\n"
        )
        paragraphs.append(p)
        cur_chars += len(p)
        idx += 1
    body = nonce + "".join(paragraphs)
    return (
        body
        + "\nBased strictly on the telemetry log above, summarize the key performance "
        "patterns across the sections in 3 concise bullet points."
    )


def detect_model_id(base_url: str) -> str:
    req = urllib.request.Request(f"{base_url}/v1/models")
    with urllib.request.urlopen(req, timeout=15) as r:
        data = json.loads(r.read().decode())
    return data["data"][0]["id"]


async def stream_one_request(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    temperature: float,
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    import aiohttp

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if temperature == 0.0:
        payload["top_p"] = 1.0
    if extra_body:
        payload.update(extra_body)

    t_start = time.perf_counter()
    t_first_token: float | None = None
    chunk_times: list[float] = []
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage: dict[str, Any] = {}

    timeout = aiohttp.ClientTimeout(total=600)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.post(
            f"{base_url}/v1/chat/completions",
            json=payload,
            headers={"Authorization": "Bearer EMPTY"},
        ) as resp:
            if resp.status != 200:
                text = await resp.text()
                raise RuntimeError(f"HTTP {resp.status}: {text[:500]}")
            buf = b""
            async for raw in resp.content.iter_any():
                buf += raw
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    line = line.strip()
                    if not line or not line.startswith(b"data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == b"[DONE]":
                        continue
                    obj = json.loads(data_str)
                    if obj.get("usage"):
                        usage = obj["usage"]
                    choices = obj.get("choices") or []
                    if choices:
                        delta = choices[0].get("delta") or {}
                        c = delta.get("content") or ""
                        r = delta.get("reasoning_content") or delta.get("reasoning") or ""
                        if c or r:
                            now = time.perf_counter()
                            if t_first_token is None:
                                t_first_token = now
                            chunk_times.append(now)
                            if c:
                                content_parts.append(c)
                            if r:
                                reasoning_parts.append(r)

    t_end = time.perf_counter()
    ttft = (t_first_token - t_start) if t_first_token is not None else (t_end - t_start)
    total_time = t_end - t_start
    decode_time = max(1e-6, t_end - (t_first_token or t_start))
    prompt_tokens = usage.get("prompt_tokens", 0)
    completion_tokens = usage.get("completion_tokens", 0)
    decode_tok_s = (
        (completion_tokens - 1) / decode_time
        if completion_tokens > 1 and t_first_token is not None
        else 0.0
    )
    e2e_tok_s = completion_tokens / max(1e-6, total_time)
    prefill_tok_s = prompt_tokens / max(1e-6, ttft) if prompt_tokens > 0 else 0.0

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "ttft_ms": ttft * 1000.0,
        "total_s": total_time,
        "decode_s": decode_time,
        "decode_tok_s": decode_tok_s,
        "e2e_tok_s": e2e_tok_s,
        "prefill_tok_s": prefill_tok_s,
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
    }


async def run_decode_bench(
    base_url: str,
    model: str,
    max_tokens: int,
    concurrency: int,
    thinking: bool,
    temperature: float,
) -> dict[str, Any]:
    extra = (
        {"chat_template_kwargs": {"enable_thinking": True}}
        if thinking
        else {"chat_template_kwargs": {"enable_thinking": False}}
    )
    # Warmup
    await stream_one_request(
        base_url,
        model,
        [{"role": "user", "content": "Say hello in five words."}],
        max_tokens=32,
        temperature=0.0,
        extra_body=extra,
    )

    if concurrency == 1:
        results = []
        for p in REALISTIC_PROMPTS:
            r = await stream_one_request(
                base_url,
                model,
                [{"role": "user", "content": p}],
                max_tokens=max_tokens,
                temperature=temperature,
                extra_body=extra,
            )
            results.append(r)
        decode_rates = [r["decode_tok_s"] for r in results]
        e2e_rates = [r["e2e_tok_s"] for r in results]
        ttfts = [r["ttft_ms"] for r in results]
        return {
            "concurrency": 1,
            "thinking": thinking,
            "temperature": temperature,
            "num_prompts": len(results),
            "median_decode_tok_s": statistics.median(decode_rates),
            "mean_decode_tok_s": statistics.mean(decode_rates),
            "min_decode_tok_s": min(decode_rates),
            "max_decode_tok_s": max(decode_rates),
            "median_e2e_tok_s": statistics.median(e2e_rates),
            "median_ttft_ms": statistics.median(ttfts),
            "per_prompt": [
                {
                    "prompt_tokens": r["prompt_tokens"],
                    "completion_tokens": r["completion_tokens"],
                    "ttft_ms": round(r["ttft_ms"], 1),
                    "decode_tok_s": round(r["decode_tok_s"], 2),
                    "e2e_tok_s": round(r["e2e_tok_s"], 2),
                }
                for r in results
            ],
        }
    else:
        prompts = [REALISTIC_PROMPTS[i % len(REALISTIC_PROMPTS)] for i in range(concurrency)]
        # Make each unique so prefix cache doesn't distort
        prompts = [f"[Request #{i} - {time.time_ns()}] " + p for i, p in enumerate(prompts)]
        t0 = time.perf_counter()
        results = await asyncio.gather(
            *[
                stream_one_request(
                    base_url,
                    model,
                    [{"role": "user", "content": p}],
                    max_tokens=max_tokens,
                    temperature=temperature,
                    extra_body=extra,
                )
                for p in prompts
            ]
        )
        wall = time.perf_counter() - t0
        total_out = sum(r["completion_tokens"] for r in results)
        return {
            "concurrency": concurrency,
            "thinking": thinking,
            "temperature": temperature,
            "total_output_tokens": total_out,
            "wall_s": round(wall, 3),
            "aggregate_tok_s": round(total_out / wall, 2),
            "median_per_req_decode_tok_s": round(
                statistics.median([r["decode_tok_s"] for r in results]), 2
            ),
            "median_ttft_ms": round(
                statistics.median([r["ttft_ms"] for r in results]), 1
            ),
        }


async def run_prefill_bench(
    base_url: str,
    model: str,
    lengths: list[int],
    repeats: int,
) -> list[dict[str, Any]]:
    extra = {"chat_template_kwargs": {"enable_thinking": False}}
    # Warmup
    await stream_one_request(
        base_url,
        model,
        [{"role": "user", "content": make_long_prompt(1024, 999)}],
        max_tokens=16,
        temperature=0.0,
        extra_body=extra,
    )
    out = []
    for target_len in lengths:
        runs = []
        for rep in range(repeats):
            prompt = make_long_prompt(target_len, seed_id=target_len * 10 + rep)
            r = await stream_one_request(
                base_url,
                model,
                [{"role": "user", "content": prompt}],
                max_tokens=32,
                temperature=0.0,
                extra_body=extra,
            )
            runs.append(r)
        out.append(
            {
                "target_tokens": target_len,
                "actual_prompt_tokens": runs[0]["prompt_tokens"],
                "median_ttft_ms": round(statistics.median([r["ttft_ms"] for r in runs]), 1),
                "median_prefill_tok_s": round(
                    statistics.median([r["prefill_tok_s"] for r in runs]), 1
                ),
                "runs_ttft_ms": [round(r["ttft_ms"], 1) for r in runs],
                "runs_prefill_tok_s": [round(r["prefill_tok_s"], 1) for r in runs],
            }
        )
    return out


async def run_fidelity_dump(base_url: str, model: str, out_path: str) -> None:
    """Dump deterministic greedy outputs for exact comparison across configs."""
    prompts = [
        ("math", "Compute 347 * 829 step by step and state the exact integer answer."),
        ("code", "Write a Python function `quicksort(arr)` using Lomuto partition and trace it on [5, 1, 4, 2, 8]."),
        ("logic", "Three boxes are labeled Apples, Oranges, and Mixed. All labels are wrong. You pick one fruit from the Mixed box and get an Apple. Deduce the contents of all three boxes."),
        ("long_needle", make_long_prompt(8192, seed_id=12345).replace("Section 50 ", "Section 50 [SECRET_CODE=ALPHA-9182-OMEGA] ") + "\nWhat is the exact SECRET_CODE mentioned in Section 50?"),
    ]
    extra = {"chat_template_kwargs": {"enable_thinking": False}}
    records = []
    for name, p in prompts:
        r = await stream_one_request(
            base_url,
            model,
            [{"role": "user", "content": p}],
            max_tokens=256,
            temperature=0.0,
            extra_body=extra,
        )
        records.append(
            {
                "name": name,
                "prompt_tokens": r["prompt_tokens"],
                "completion_tokens": r["completion_tokens"],
                "content": r["content"],
                "reasoning": r["reasoning"],
            }
        )
    with open(out_path, "w") as f:
        json.dump(records, f, indent=2)
    print(f"Saved fidelity dump to {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default=None)
    ap.add_argument("--mode", choices=["decode", "prefill", "all", "fidelity"], default="all")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--prefill-lens", default="4096,16384,32768,65536")
    ap.add_argument("--prefill-repeats", type=int, default=2)
    ap.add_argument("--concurrencies", default="1,4,8")
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    model = args.model or detect_model_id(args.base_url)
    print(f"Target server: {args.base_url}  model: {model}")

    if args.mode == "fidelity":
        asyncio.run(run_fidelity_dump(args.base_url, model, args.out or "fidelity.json"))
        return

    report: dict[str, Any] = {"base_url": args.base_url, "model": model}
    if args.mode in ("decode", "all"):
        report["decode"] = []
        for c in [int(x) for x in args.concurrencies.split(",")]:
            res = asyncio.run(
                run_decode_bench(
                    args.base_url,
                    model,
                    args.max_tokens,
                    c,
                    args.thinking,
                    args.temperature,
                )
            )
            report["decode"].append(res)
            print(f"[DECODE c={c}] {json.dumps(res)}")

    if args.mode in ("prefill", "all"):
        lens = [int(x) for x in args.prefill_lens.split(",")]
        res = asyncio.run(run_prefill_bench(args.base_url, model, lens, args.prefill_repeats))
        report["prefill"] = res
        print(f"[PREFILL] {json.dumps(res, indent=2)}")

    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)
        print(f"Saved report to {args.out}")


if __name__ == "__main__":
    main()
