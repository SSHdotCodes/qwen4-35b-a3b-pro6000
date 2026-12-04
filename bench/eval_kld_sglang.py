#!/usr/bin/env python3
"""Measure exact prompt-token top-K logprob KLD between two SGLang server runs."""
import argparse
import json
import math
import urllib.request

PASSAGES = {
    "code": """```python
from __future__ import annotations
import heapq
from dataclasses import dataclass, field
from typing import Callable, Generic, Hashable, Iterable, Optional, TypeVar

T = TypeVar("T", bound=Hashable)

@dataclass(order=True)
class PrioritizedItem(Generic[T]):
    priority: float
    seq: int
    item: T = field(compare=False)

class IndexedMinHeap(Generic[T]):
    def __init__(self, items: Iterable[tuple[T, float]] = ()) -> None:
        self._heap: list[PrioritizedItem[T]] = []
        self._latest: dict[T, tuple[float, int]] = {}
        self._seq = 0
        for item, prio in items:
            self.push_or_update(item, prio)

    def push_or_update(self, item: T, priority: float) -> None:
        self._seq += 1
        self._latest[item] = (priority, self._seq)
        heapq.heappush(self._heap, PrioritizedItem(priority, self._seq, item))

    def pop_min(self) -> tuple[T, float]:
        while self._heap:
            entry = heapq.heappop(self._heap)
            cur = self._latest.get(entry.item)
            if cur is not None and cur[1] == entry.seq:
                del self._latest[entry.item]
                return entry.item, entry.priority
        raise KeyError("pop from empty heap")

def dijkstra(graph: dict[T, list[tuple[T, float]]], source: T) -> tuple[dict[T, float], dict[T, Optional[T]]]:
    dist: dict[T, float] = {source: 0.0}
    parent: dict[T, Optional[T]] = {source: None}
    pq = IndexedMinHeap([(source, 0.0)])
    while pq._latest:
        u, d = pq.pop_min()
        if d > dist[u]:
            continue
        for v, w in graph.get(u, ()):
            if w < 0:
                raise ValueError("negative edge weight")
            nd = d + w
            if nd < dist.get(v, math.inf):
                dist[v] = nd
                parent[v] = u
                pq.push_or_update(v, nd)
    return dist, parent
```""",
    "math": """Theorem (Euler's Formula for Polyhedra and Planar Graphs).
Let G = (V, E) be a connected planar simple graph drawn in the plane without edge crossings, dividing the plane into F faces (including the unbounded outer face). Then |V| - |E| + F = 2.

Proof by induction on the number of edges |E|.
Base case: If G is a tree, then |E| = |V| - 1 and there is only F = 1 unbounded face, so |V| - (|V| - 1) + 1 = 2.
Inductive step: Suppose G is not a tree. Then G contains at least one cycle C. Choose any edge e on C. Removing e yields a connected planar graph G' = (V, E \\ {e}) with |V'| = |V| and |E'| = |E| - 1. Because e lies on a cycle, the Jordan Curve Theorem implies that e separates two distinct faces f_1 and f_2 in the planar embedding of G. Deleting e merges f_1 and f_2 into a single face without disconnecting G, so F' = F - 1. By the inductive hypothesis, |V'| - |E'| + F' = 2, hence |V| - (|E| - 1) + (F - 1) = |V| - |E| + F = 2.

Corollary: For any connected simple planar graph with |V| >= 3, every face has degree at least 3, so 2|E| >= 3F, which implies |E| <= 3|V| - 6. Consequently K_5 (with 5 vertices and 10 > 9 edges) is non-planar. Moreover, if G is triangle-free (such as K_{3,3}), every face has degree at least 4, yielding 2|E| >= 4F and |E| <= 2|V| - 4; since K_{3,3} has 6 vertices and 9 > 8 edges, K_{3,3} is also non-planar.""",
    "agentic": """You are an autonomous systems engineer debugging a distributed KV store outage.
Incident report #4821:
- Cluster: 5 Raft nodes (raft-0..raft-4), replication factor 3, lease-based linearizable reads enabled.
- Symptom: After a 4.2-second network partition isolated raft-2 (the former leader), clients observed stale reads for 1.8 seconds before returning HTTP 503.
- Log excerpt from raft-2:
  10:14:02.114Z WARN  heartbeat acks=1/5 (quorum=3), lease_valid_until=10:14:05.900Z
  10:14:03.400Z INFO  serving GET /v1/keys/billing:cursor via local lease read (term=42, commit=991840)
  10:14:04.012Z INFO  raft-0 elected leader for term=43, committed index=991845
  10:14:05.905Z WARN  leader lease expired, stepping down to follower

Root cause analysis:
1. Lease duration was configured as election_timeout * 1.5 instead of strictly less than election_timeout / clock_drift_bound.
2. Clock skew on raft-2 (+620ms relative to NTP stratum-1) further extended the perceived lease window past term 43 election.
3. Recommended fix: set lease_duration <= election_timeout / (1 + max_clock_drift) - safety_margin, or fall back to ReadIndex quorum heartbeats whenever heartbeat RTT exceeds 0.4 * election_timeout.""",
    "prose": """The architecture of modern sparse mixture-of-experts transformers decouples parameter capacity from per-token floating-point operations, shifting single-stream autoregressive inference firmly into the memory-bandwidth regime. On workstation Blackwell GPUs featuring 96 gigabytes of GDDR7 memory at 1,792 gigabytes per second, reading active expert weights dominates decode latency at batch size one, while chunked prefill at 8,192 tokens rapidly becomes compute-bound in low-precision tensor cores. Hybrid architectures combining gated delta-network linear recurrences with periodic sparse full attention further reduce key-value cache footprints by an order of magnitude, enabling million-token context windows to remain resident alongside forty-gigabyte quantized checkpoints without sacrificing retrieval accuracy across long documents or multi-turn coding sessions.""",
}


def post_json(url: str, payload: dict) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def dump_logprobs(base_url: str, out_path: str) -> None:
    out = {}
    for name, text in PASSAGES.items():
        res = post_json(
            f"{base_url}/generate",
            {
                "text": text,
                "sampling_params": {"max_new_tokens": 1, "temperature": 0.0},
                "return_logprob": True,
                "logprob_start_len": 0,
                "top_logprobs_num": 20,
            },
        )
        meta = res["meta_info"]
        out[name] = {
            "input_token_logprobs": meta["input_token_logprobs"],
            "input_top_logprobs": meta["input_top_logprobs"],
        }
    with open(out_path, "w") as f:
        json.dump(out, f)
    print(f"Saved logprob dump to {out_path} ({sum(len(v['input_token_logprobs']) for v in out.values())} tokens)")


def compare(ref_path: str, cand_path: str) -> None:
    ref = json.load(open(ref_path))
    cand = json.load(open(cand_path))
    all_klds = []
    all_nll_ref = []
    all_nll_cand = []
    top1_match = 0
    top1_total = 0
    for name in PASSAGES:
        r_tok = ref[name]["input_token_logprobs"]
        c_tok = cand[name]["input_token_logprobs"]
        r_top = ref[name]["input_top_logprobs"]
        c_top = cand[name]["input_top_logprobs"]
        dom_klds = []
        for i in range(1, min(len(r_top), len(c_top))):
            rt = r_top[i]
            ct = c_top[i]
            if not rt or not ct:
                continue
            r_map = {tid: lp for lp, tid, *_ in rt}
            c_map = {tid: lp for lp, tid, *_ in ct}
            r_top1 = rt[0][1]
            c_top1 = ct[0][1]
            top1_total += 1
            if r_top1 == c_top1:
                top1_match += 1
            # Renormalized top-20 KLD: KL(P_ref || P_cand) over ref's top-20 support
            r_max = max(r_map.values())
            r_ps = {k: math.exp(v - r_max) for k, v in r_map.items()}
            r_z = sum(r_ps.values())
            c_min = min(c_map.values()) - 2.0
            kld = 0.0
            for tid, u in r_ps.items():
                p = u / r_z
                lp_r = r_map[tid]
                lp_c = c_map.get(tid, c_min)
                kld += p * max(-20.0, min(20.0, lp_r - lp_c))
            # Clip tiny negative floating noise from top-20 truncation
            dom_klds.append(max(0.0, kld))
            if r_tok[i][0] is not None and c_tok[i][0] is not None:
                all_nll_ref.append(-r_tok[i][0])
                all_nll_cand.append(-c_tok[i][0])
        mean_kld = sum(dom_klds) / max(1, len(dom_klds))
        all_klds.extend(dom_klds)
        print(f"  {name:8s}: n={len(dom_klds):3d} tok | mean_KLD={mean_kld:.6f}")
    overall_kld = sum(all_klds) / max(1, len(all_klds))
    ppl_r = math.exp(sum(all_nll_ref) / len(all_nll_ref))
    ppl_c = math.exp(sum(all_nll_cand) / len(all_nll_cand))
    print(
        f"OVERALL: mean_KLD={overall_kld:.6f} | top1_agree={top1_match}/{top1_total} ({top1_match/top1_total*100:.2f}%) | PPL ref={ppl_r:.4f} vs cand={ppl_c:.4f} (delta={ppl_c-ppl_r:+.4f})"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dump", "compare"])
    ap.add_argument("--base-url", default="http://127.0.0.1:30002")
    ap.add_argument("--out", default="kld_dump.json")
    ap.add_argument("--ref")
    ap.add_argument("--cand")
    args = ap.parse_args()
    if args.cmd == "dump":
        dump_logprobs(args.base_url, args.out)
    else:
        compare(args.ref, args.cand)
