#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import json, sys, time, urllib.request
BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080"
TAG = sys.argv[2] if len(sys.argv) > 2 else "run"
NREP = int(sys.argv[3]) if len(sys.argv) > 3 else 3
KEY = "YOUR_API_KEY"
def post(path, payload, timeout=600):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + KEY})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())
para = ("In distributed systems, consensus protocols ensure that a cluster of machines agrees on a single "
        "ordering of events even when some nodes crash or messages are delayed. Raft separates leader election, "
        "log replication and safety, which makes the algorithm easier to reason about than Paxos. "
        "在数据库存储引擎中，写前日志、页缓存和后台刷盘共同决定事务的持久性与吞吐。\n")
tok = post("/tokenize", {"content": para * 600, "add_special": False})["tokens"]
res = []
for rep in range(NREP):
    payload = {"prompt": tok[:200], "n_predict": 256, "temperature": 0.0, "top_k": 1, "top_p": 1.0,
               "min_p": 0.0, "presence_penalty": 0.0, "repeat_penalty": 1.0, "seed": 1,
               "ignore_eos": True, "cache_prompt": False, "stream": False}
    t0 = time.time()
    r = post("/completion", payload)
    dt = time.time() - t0
    tm = r.get("timings", {})
    pd = tm.get("predicted_per_second", 0)
    pp = tm.get("prompt_per_second", 0)
    res.append(pd)
    print(f"[{TAG}] rep{rep} decode={pd:.2f}t/s prefill={pp:.1f} wall={dt:.2f}s", flush=True)
print(f"[{TAG}] MEAN decode={sum(res)/len(res):.2f} min={min(res):.2f} max={max(res):.2f}", flush=True)
