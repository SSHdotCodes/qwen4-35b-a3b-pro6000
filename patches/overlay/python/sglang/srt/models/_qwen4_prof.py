"""Lightweight opt-in CUDA-event profiler for Qwen4 optimization (disabled by default)."""
import os
import logging
import torch

logger = logging.getLogger(__name__)

PROF_STEP = os.environ.get("SGLANG_QWEN4_PROF", "0") == "1"
PROF_LAYERS = os.environ.get("SGLANG_QWEN4_PROF_LAYERS", "0") == "1"


class _LayerProf:
    def __init__(self):
        self.events = []  # list of (tag, start_ev, end_ev)
        self.calls = 0

    def rec(self, tag: str):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        return (tag, s, e)

    def end(self, tok):
        tok[2].record()
        self.events.append(tok)

    def flush(self, label: str):
        if not self.events:
            return
        torch.cuda.synchronize()
        totals = {}
        counts = {}
        for tag, s, e in self.events:
            ms = s.elapsed_time(e)
            totals[tag] = totals.get(tag, 0.0) + ms
            counts[tag] = counts.get(tag, 0) + 1
        self.events.clear()
        self.calls += 1
        tot = sum(totals.values())
        parts = ", ".join(
            f"{k}={totals[k]:.2f}ms({counts[k]})"
            for k in sorted(totals, key=lambda x: -totals[x])
        )
        logger.info("[Q4_LPROF %s #%d] total=%.2fms | %s", label, self.calls, tot, parts)


LAYER_PROF = _LayerProf()
