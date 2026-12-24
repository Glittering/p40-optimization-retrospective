#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Long-context prefill/decode timing (50k / 100k / 200k) against llama-server."""
import json, sys, time, urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080"
TAG = sys.argv[2] if len(sys.argv) > 2 else "long"
KEY = "YOUR_API_KEY"
OUT = int(sys.argv[3]) if len(sys.argv) > 3 else 128
TARGETS = [int(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else [48000, 100000, 200000]

def post(path, payload, timeout=5400):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + KEY},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))

para = (
    "In distributed systems, consensus protocols ensure that a cluster of machines agrees on a single "
    "ordering of events even when some nodes crash or messages are delayed. Raft separates leader election, "
    "log replication and safety, which makes the algorithm easier to reason about than Paxos. "
    "在数据库存储引擎中，写前日志、页缓存和后台刷盘共同决定事务的持久性与吞吐。\n"
)
# one block of natural token ids, then cycle it to the exact target length
blk = post("/tokenize", {"content": para * 20, "add_special": False})["tokens"]
print(f"[{TAG}] token block = {len(blk)} tokens, out={OUT}", flush=True)

def make_ids(n):
    reps = (n + len(blk) - 1) // len(blk)
    return (blk * reps)[:n]

# warmup
r = post("/completion", {"prompt": make_ids(1024), "n_predict": 8, "temperature": 0.0, "top_k": 1,
                         "top_p": 1.0, "min_p": 0.0, "repeat_penalty": 1.0, "seed": 1,
                         "ignore_eos": True, "cache_prompt": False, "stream": False})
print(f"[{TAG}] warmup ok: {r.get('timings', {}).get('prompt_per_second', 0):.1f} t/s prefill", flush=True)

for n_in in TARGETS:
    ids = make_ids(n_in)
    payload = {
        "prompt": ids,
        "n_predict": OUT,
        "temperature": 0.0,
        "top_k": 1,
        "top_p": 1.0,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "repeat_penalty": 1.0,
        "seed": 1,
        "ignore_eos": True,
        "cache_prompt": False,
        "stream": False,
    }
    t0 = time.time()
    try:
        r = post("/completion", payload)
    except Exception as e:
        print(f"[{TAG}] in={n_in} ERROR {e}", flush=True)
        continue
    wall = time.time() - t0
    tm = r.get("timings", {})
    print(
        f"[{TAG}] in={n_in:6d} prompt_n={tm.get('prompt_n')} out={tm.get('predicted_n')} "
        f"prefill={tm.get('prompt_per_second', 0):.1f}t/s({tm.get('prompt_ms', 0)/1000:.1f}s) "
        f"decode={tm.get('predicted_per_second', 0):.2f}t/s({tm.get('predicted_ms', 0)/1000:.1f}s) "
        f"wall={wall:.1f}s",
        flush=True,
    )
    extra = {k: v for k, v in tm.items() if k not in ("prompt_n", "prompt_ms", "prompt_per_second",
                                                      "predicted_n", "predicted_ms", "predicted_per_second")}
    if extra:
        print(f"[{TAG}] in={n_in} extra_timings={json.dumps(extra, ensure_ascii=False)[:400]}", flush=True)
