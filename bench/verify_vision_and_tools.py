#!/usr/bin/env python3
"""Verify vision (2048px + 4K), tool calling, reasoning parser, and 64K long-context decode/recall."""
import argparse
import base64
import io
import json
import time
import urllib.request

from PIL import Image, ImageDraw


def post_json(url: str, payload: dict, timeout: int = 180) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def make_test_image_b64(width: int, height: int) -> str:
    img = Image.new("RGB", (width, height), (25, 35, 65))
    draw = ImageDraw.Draw(img)
    # Draw distinct colored shapes in quadrants
    draw.rectangle([width // 10, height // 10, width * 4 // 10, height * 4 // 10], fill=(230, 50, 50))
    draw.ellipse([width * 6 // 10, height // 10, width * 9 // 10, height * 4 // 10], fill=(40, 210, 90))
    draw.rectangle([width // 10, height * 6 // 10, width * 9 // 10, height * 85 // 100], fill=(240, 200, 40))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_vision(base_url: str, model: str) -> dict:
    res = {}
    for label, (w, h) in [("2048x2048", (2048, 2048)), ("3840x2160_4K", (3840, 2160))]:
        b64 = make_test_image_b64(w, h)
        t0 = time.perf_counter()
        out = post_json(
            f"{base_url}/v1/chat/completions",
            {
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                            {"type": "text", "text": "List the colors and shapes visible in this image concisely."},
                        ],
                    }
                ],
                "max_tokens": 128,
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        dt = time.perf_counter() - t0
        msg = out["choices"][0]["message"]
        txt = (msg.get("content") or "").strip()
        ok = any(c in txt.lower() for c in ("red", "green", "yellow"))
        res[label] = {
            "ok": ok,
            "latency_s": round(dt, 2),
            "prompt_tokens": out.get("usage", {}).get("prompt_tokens"),
            "snippet": txt[:140],
        }
        print(f"  [VISION {label}] ok={ok} latency={dt:.2f}s prompt_toks={res[label]['prompt_tokens']} | {txt[:100]!r}")
    return res


def test_tools_and_reasoning(base_url: str, model: str) -> dict:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file from disk.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer"},
                    },
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "run_shell",
                "description": "Execute a shell command.",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                },
            },
        },
    ]
    out = post_json(
        f"{base_url}/v1/chat/completions",
        {
            "model": model,
            "messages": [
                {"role": "system", "content": "You are a helpful coding assistant. Use tools when needed."},
                {"role": "user", "content": "Please read /etc/hostname starting at line 1 using the read_file tool."},
            ],
            "tools": tools,
            "tool_choice": "auto",
            "max_tokens": 512,
            "temperature": 0.0,
        },
    )
    msg = out["choices"][0]["message"]
    tcs = msg.get("tool_calls") or []
    rc = msg.get("reasoning_content")
    valid_tc = False
    if tcs:
        fn = tcs[0].get("function", {})
        try:
            args = json.loads(fn.get("arguments", "{}"))
            valid_tc = fn.get("name") == "read_file" and args.get("path") == "/etc/hostname"
        except Exception:
            valid_tc = False
    res = {
        "valid_tool_call": valid_tc,
        "has_reasoning_content": bool(rc),
        "tool_calls": tcs,
        "reasoning_len": len(rc or ""),
    }
    print(f"  [TOOLS+REASONING] valid_tc={valid_tc} has_reasoning={bool(rc)} (len={len(rc or '')}) tc={tcs[:1]}")
    return res


def test_long_ctx(base_url: str, model: str) -> dict:
    # ~64K tokens with embedded unique needle at ~45% depth
    filler = (
        "Telemetry cycle log entry: node=vega-01 subsystem=gdn-cache status=nominal "
        "throughput_gbps=1482.5 temp_c=62 power_w=310 queue_depth=4 errors=0.\n"
    )
    needle = "\nCRITICAL_OVERRIDE_CODE: The secret verification token for Sector-9 is COBALT-7741-OMEGA.\n"
    blocks_before = 1200
    blocks_after = 1400
    prompt = (
        "Read the following telemetry log carefully and extract the secret verification token for Sector-9.\n\n"
        + (filler * blocks_before)
        + needle
        + (filler * blocks_after)
        + "\nQuestion: What is the exact secret verification token for Sector-9? Reply with ONLY the token."
    )
    t0 = time.perf_counter()
    # Stream to separate TTFT and decode speed
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 128,
                "temperature": 0.0,
                "stream": True,
                "stream_options": {"include_usage": True},
                "chat_template_kwargs": {"enable_thinking": False},
            }
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    first_tok_t = None
    chunks = []
    usage = {}
    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or ""
                if txt:
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    chunks.append(txt)
    t_end = time.perf_counter()
    full_txt = "".join(chunks).strip()
    ptoks = usage.get("prompt_tokens", 0)
    ctoks = usage.get("completion_tokens", len(chunks))
    ttft = (first_tok_t - t0) if first_tok_t else (t_end - t0)
    prefill_tps = ptoks / max(ttft, 1e-6)
    ok = "COBALT-7741-OMEGA" in full_txt
    res = {
        "ok": ok,
        "prompt_tokens": ptoks,
        "completion_tokens": ctoks,
        "ttft_s": round(ttft, 2),
        "prefill_tok_s": round(prefill_tps, 1),
        "reply": full_txt[:100],
    }
    print(f"  [LONG_CTX {ptoks} tok] ok={ok} ttft={ttft:.2f}s prefill={prefill_tps:.0f} tok/s reply={full_txt[:80]!r}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:30002")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = {
        "vision": test_vision(args.base_url, args.model),
        "tools_and_reasoning": test_tools_and_reasoning(args.base_url, args.model),
        "long_ctx": test_long_ctx(args.base_url, args.model),
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved verification report to {args.out}")


if __name__ == "__main__":
    main()
