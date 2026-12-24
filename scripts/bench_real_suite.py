#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Realistic multi-task decode benchmark for llama-server (chat template + sampling).

Usage: python3 bench_real_suite.py <base_url> <tag> [n_predict] [reps]
Reports per-task and aggregate: decode t/s, draft acceptance (accepted/draft_n), prompt tokens.
"""
import json, os, sys, time, urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080"
TAG = sys.argv[2] if len(sys.argv) > 2 else "cfg"
NPRED = int(sys.argv[3]) if len(sys.argv) > 3 else 256
REPS = int(sys.argv[4]) if len(sys.argv) > 4 else 1
KEY = os.environ.get("LLAMA_API_KEY", "")

def post(path, payload, timeout=1200):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + KEY})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())

TASKS = [
    ("code_zh", [
        {"role": "user", "content": "请用 Python 写一个合并两个有序链表的函数，要求处理空链表和相等元素的情况，并说明时间复杂度。"}
    ]),
    ("debug_en", [
        {"role": "user", "content": "Review this Python function. What does it return for [1, 2, 3, 4] and [1, 2, 3, 4, 5]? There is a bug for even-length inputs; explain it and give the corrected version.\n\n```python\ndef find_median(xs):\n    s = sorted(xs)\n    n = len(s)\n    if n % 2 == 1:\n        return s[n // 2]\n    return s[n // 2] + s[n // 2 - 1] / 2\n```"}
    ]),
    ("explain_en", [
        {"role": "user", "content": "Explain how TCP congestion control works, covering slow start, congestion avoidance, fast retransmit and fast recovery, and when each phase is triggered."}
    ]),
    ("math_zh", [
        {"role": "user", "content": "甲、乙两车从相距 420 公里的两地同时相向而行，甲车速度 60 km/h，乙车速度 80 km/h。甲车出发 30 分钟后乙车才出发（甲继续行驶），问乙车出发后多久相遇？相遇时甲共行驶多远？请分步计算并说明每一步依据。"}
    ]),
    ("summary_zh", [
        {"role": "user", "content": "请用 150 字左右总结下面这段内容，面向非技术读者：\n\n在一台配备 24GB 显存的旧款加速卡上运行 350 亿参数的混合专家模型，关键瓶颈并不总是算力。混合专家结构每个词元只激活约 30 亿参数，但需要在每一步从显存读取被选中专家的权重；当上下文较长时，注意力层与索引层又要扫描整条键值缓存，显存带宽和访存模式成为主导因素。工程上常见的应对是把键值缓存量化到 8 位、把注意力改为只读少量候选位置的稀疏检索、用投机解码一次验证多个候选词元，以及减少小算子发射次数。这些手段之间会互相影响：例如稀疏化之后，键值反量化开销被摊薄，量化缓存的速度损失就变得可以忽略。另外，主机内存也要留出余量，否则页面回收会把解码速度拖垮。"}
    ]),
    ("json_extract", [
        {"role": "user", "content": "从下面的文字中提取所有订单，输出严格 JSON 数组（不要 markdown 代码块和额外文字）。字段：customer, phone, date, items（每项含 model, qty, unit_price）, total。\n\n客户张伟（手机 13800138000）于 2026 年 3 月 12 日购买了 2 台型号 X200 的工业相机，单价 4800 元。客户李娜于 2026 年 4 月 5 日购买了 1 台 X200 和 3 台 Y300，Y300 单价 3200 元，她的电话是 13912345678。客户王强在 2026 年 5 月 20 日买了 4 台 Y300，电话 13700001111。"}
    ]),
    ("translate_zh2en", [
        {"role": "user", "content": "把下面这段中文翻译成自然、地道的英文：\n\n在存储引擎中，写前日志、页缓存和后台刷盘共同决定事务的持久性与吞吐。写入请求先追加日志再修改内存页，事务提交时日志落盘即可返回；脏页在后台异步刷回磁盘，既合并了随机写，也能在崩溃恢复时重放日志。代价是缓存占用与刷盘抖动，需要在延迟和吞吐之间权衡。"}
    ]),
    ("agent_tool", [
        {"role": "system", "content": "You are a careful coding assistant running in a repository at /work/proj. You can call these tools:\n- read_file(path, offset, limit): read lines from a file\n- bash(cmd): run a shell command\n- write_file(path, content): overwrite a file\nRespond with a tool call as JSON in a fenced block when you need information; otherwise answer directly and concisely."},
        {"role": "user", "content": "Check what Python version this project requires and what its main dependencies are."},
        {"role": "assistant", "content": "```json\n{\"tool\": \"read_file\", \"args\": {\"path\": \"./pyproject.toml\", \"offset\": 1, \"limit\": 80}}\n```"},
        {"role": "user", "content": "Tool result (read_file ./pyproject.toml):\n[project]\nname = \"p40-infer\"\nversion = \"0.4.2\"\nrequires-python = \">=3.11\"\ndependencies = [\n  \"numpy>=1.26\",\n  \"uvloop>=0.19\",\n  \"httpx[http2]>=0.27\",\n  \"pydantic>=2.6\",\n]\n[project.optional-dependencies]\ndev = [\"pytest>=8.0\", \"ruff>=0.4\"]\n\nSummarize the Python requirement and main dependencies, and mention one practical consequence of using uvloop here."}
    ]),
    ("plan_zh", [
        {"role": "user", "content": "我在一台 24GB 显存的旧卡上跑 35B-A3B 混合专家模型，上下文开到 512K，键值缓存用 8 位量化。现在真实对话的生成速度大约是每秒 50 个词元，长上下文预填速度约每秒 600 个词元。请评估还有哪些值得尝试的提速方向，按收益和风险排序，并指出哪些方向不值得做。"}
    ]),
    ("code_long_zh", [
        {"role": "user", "content": """下面是项目里的一个 Python 模块，线上发现当输入记录数超过 1000 且存在重复 id 时结果会出错，并且偶尔会抛出 KeyError。请阅读代码，指出根因，给出修复后的完整实现（接口不变），并补 3 个覆盖边界情况的 pytest 测试。

```python
from dataclasses import dataclass, field
from collections import defaultdict


@dataclass
class Record:
    id: str
    group: str
    score: float
    tags: list = field(default_factory=list)


class RecordStore:
    def __init__(self, capacity=1024):
        self.capacity = capacity
        self._by_id = {}
        self._by_group = defaultdict(list)
        self._order = []
        self._sum = 0.0
        self._count = 0

    def add(self, rec):
        if len(self._by_id) >= self.capacity:
            self._evict_one()
        self._by_id[rec.id] = rec
        self._by_group[rec.group].append(rec.id)
        self._order.append(rec.id)
        self._sum += rec.score
        self._count += 1

    def add_many(self, recs):
        for r in recs:
            self.add(r)

    def _evict_one(self):
        victim = self._order.pop(0)
        rec = self._by_id.pop(victim)
        self._sum -= rec.score
        self._count -= 1
        bucket = self._by_group[rec.group]
        bucket.remove(victim)
        if not bucket:
            del self._by_group[rec.group]

    def get(self, rid):
        return self._by_id.get(rid)

    def group_top(self, group, k=10):
        ids = self._by_group[group]
        recs = [self._by_id[i] for i in ids]
        recs.sort(key=lambda r: r.score, reverse=True)
        return recs[:k]

    def merge_from(self, other):
        for rid, rec in other._by_id.items():
            self.add(rec)

    def stats(self):
        avg = self._sum / self._count
        return {"count": self._count, "avg": avg, "groups": len(self._by_group)}

    def export(self):
        return json.dumps([self._by_id[i] for i in self._order], default=lambda o: o.__dict__)
```

已知的复现步骤：先 add_many 1200 条 id 为 rec-0000 到 rec-1199 的记录，其中每 10 条里有 3 条 id 重复；随后调用 group_top 和 merge_from，再调用 export。请同时检查内存占用、重复 id 覆盖、淘汰顺序与统计值不一致的问题。"""}
    ]),
]

agg = {"pred": 0, "pred_ms": 0.0, "draft": 0, "acc": 0, "prompt": 0, "prompt_ms": 0.0}
rows = []
for rep in range(REPS):
    for name, msgs in TASKS:
        seed = 42 + rep
        pr = post("/apply-template", {"messages": msgs})
        prompt = pr["prompt"]
        payload = {
            "prompt": prompt,
            "n_predict": NPRED,
            "temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
            "repeat_penalty": 1.0, "presence_penalty": 0.0,
            "seed": seed, "ignore_eos": True, "cache_prompt": False, "stream": False,
        }
        r = post("/completion", payload)
        tm = r.get("timings", {})
        rows.append((name, tm.get("prompt_n", 0), tm.get("predicted_n", 0),
                     tm.get("prompt_per_second", 0), tm.get("predicted_per_second", 0),
                     tm.get("draft_n", 0), tm.get("draft_n_accepted", 0)))
        agg["pred"] += tm.get("predicted_n", 0); agg["pred_ms"] += tm.get("predicted_ms", 0)
        agg["draft"] += tm.get("draft_n", 0); agg["acc"] += tm.get("draft_n_accepted", 0)
        agg["prompt"] += tm.get("prompt_n", 0); agg["prompt_ms"] += tm.get("prompt_ms", 0)
        time.sleep(0.2)

print(f"[{TAG}] task          prompt_n  out   prefill   decode   draft_n  accept  mean_len")
for row in rows:
    name, pn, out, pp, pd, dn, da = row
    a = (da / dn) if dn else 0.0
    ml = out / (out - da) if out > da else 0.0
    print(f"[{TAG}] {name:<12} {pn:8d} {out:5d} {pp:8.1f} {pd:7.2f} {dn:8d}   {a:.3f}   {ml:.2f}")
dec = agg["pred"] / (agg["pred_ms"] / 1000.0) if agg["pred_ms"] else 0.0
acc = agg["acc"] / agg["draft"] if agg["draft"] else 0.0
pre = agg["prompt"] / (agg["prompt_ms"] / 1000.0) if agg["prompt_ms"] else 0.0
ml = agg["pred"] / (agg["pred"] - agg["acc"]) if agg["pred"] > agg["acc"] else 0.0
step_ms = (agg['pred_ms'] / (agg['pred'] - agg['acc'])) if agg['pred'] > agg['acc'] else 0.0
print(f"[{TAG}] AGG n_out={agg['pred']} decode={dec:.2f} t/s  acceptance={acc:.3f}  mean_len={ml:.2f}  step={step_ms:.1f}ms  "
      f"draft_n={agg['draft']}  prefill={pre:.1f} t/s ({agg['prompt_ms']/1000:.1f}s for {agg['prompt']} tok)")
