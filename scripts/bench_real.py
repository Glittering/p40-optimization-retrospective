#!/usr/bin/env python3
# Realistic decode benchmark: normal chat prompts + server default sampling.
import json, os, sys, time, urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080"
KEY = os.environ.get("LLAMA_API_KEY", "YOUR_API_KEY")

def post(path, payload, timeout=900):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + KEY})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())

prompts = [
    ("en-howto", "Explain how Raft leader election works, step by step, including term numbers and split-vote edge cases. Be concrete."),
    ("en-code", "Write a Python function that parses a pcap file without external libraries? No - write a Python function that merges two sorted lists into one sorted list, then explain its time complexity and three possible bugs."),
    ("zh-qa", "请用通俗的语言解释一下 TCP 的拥塞控制是怎么工作的，包括慢启动、拥塞避免、快重传和快恢复，并说明它们分别在什么场景下触发。"),
]

for tag, text in prompts:
    payload = {
        "prompt": text,
        "n_predict": 256,
        "temperature": 0.7, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
        "repeat_penalty": 1.0, "seed": 1, "ignore_eos": True,
        "cache_prompt": False, "stream": False,
    }
    t0 = time.time()
    r = post("/completion", payload)
    dt = time.time() - t0
    tm = r.get("timings", {})
    print(f"[{tag}] decode={tm.get('predicted_per_second',0):.2f} t/s "
          f"prefill={tm.get('prompt_per_second',0):.1f} t/s "
          f"prompt_n={tm.get('prompt_n')} out={tm.get('predicted_n')} wall={dt:.2f}s", flush=True)
