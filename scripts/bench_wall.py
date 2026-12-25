#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""End-to-end (wall clock) benchmark for llama-server chat completions.

Separates:
  - TTFT: client time from request send to first streamed token (includes prefill)
  - prefill t/s: server timings.prompt_per_second
  - decode t/s: server timings.predicted_per_second (excludes prefill)
  - wall t/s: generated tokens / total wall time (what a user feels)
"""
import json, os, sys, time, urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://192.168.0.167:8080"
KEY = os.environ.get("LLAMA_API_KEY", "")
TAG = sys.argv[2] if len(sys.argv) > 2 else "wall"

HERE = os.path.dirname(os.path.abspath(__file__))

def load_filler(n_chars):
    txt = ""
    for fn in ["README.server.md", "README-p40-b13681-cuda-tuning.txt"]:
        p = os.path.join(HERE, fn)
        if os.path.exists(p):
            txt += open(p, encoding="utf-8", errors="ignore").read() + "\n"
    while len(txt) < n_chars:
        txt += txt
    return txt[:n_chars]

def chat_stream(messages, max_tokens, temperature=1.0, top_p=0.95, top_k=20, tools=None):
    body = {
        "messages": messages, "max_tokens": max_tokens, "stream": True,
        "timings_per_token": True, "temperature": temperature,
        "top_p": top_p, "top_k": top_k,
    }
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(BASE + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + KEY})
    t0 = time.perf_counter()
    ttft = None
    content = []
    timings = None
    finish = None
    with urllib.request.urlopen(req, timeout=600) as r:
        while True:
            raw = r.readline()
            if not raw:
                break
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                j = json.loads(data)
            except Exception:
                continue
            now = time.perf_counter()
            if j.get("timings"):
                timings = j["timings"]
            ch = (j.get("choices") or [{}])[0]
            d = ch.get("delta") or {}
            txt = d.get("content")
            rc = d.get("reasoning_content")
            if txt or rc:
                if ttft is None:
                    ttft = now - t0
                if txt:
                    content.append(txt)
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
    wall = time.perf_counter() - t0
    st = timings or {}
    out_n = st.get("predicted_n", 0)
    return {
        "ttft": ttft if ttft is not None else wall,
        "wall": wall,
        "prompt_n": st.get("prompt_n", 0),
        "prompt_ms": st.get("prompt_ms", 0.0),
        "pre_tps": st.get("prompt_per_second", 0.0),
        "pred_n": out_n,
        "decode_tps": st.get("predicted_per_second", 0.0),
        "wall_tps": out_n / wall if wall > 0 else 0.0,
        "draft_n": st.get("draft_n", 0),
        "accepted": st.get("draft_n_accepted", 0),
        "finish": finish,
        "text": "".join(content),
    }

def show(name, m):
    acc = (m["accepted"] / m["draft_n"]) if m["draft_n"] else 0.0
    print(f"[{TAG}] {name:<18} prompt={m['prompt_n']:>6} out={m['pred_n']:>5} "
          f"TTFT={m['ttft']:>6.2f}s prefill={m['pre_tps']:>6.1f} t/s | "
          f"decode={m['decode_tps']:>5.1f} t/s | wall={m['wall']:>6.1f}s -> "
          f"全程={m['wall_tps']:>5.1f} t/s | acc={acc:.2f} finish={m['finish']}", flush=True)

def main():
    results = {}
    filler = load_filler(40000)

    # 1) short one-turn chat (typical web chat opener)
    msgs = [{"role": "user", "content": "请用大约 300 字解释 TCP 拥塞控制里的慢启动和拥塞避免，并举一个例子。"}]
    r = chat_stream(msgs, 512)
    show("chat_short", r); results["chat_short"] = r

    # 2) agent-like: ~3k token system prompt (coding agent instructions) + task, long answer
    sys_prompt = (
        "你是一个严谨的编程助手，运行在用户的本地开发环境里。回答时先分析再给结论，代码要完整可运行，"
        "涉及取舍时说明理由。不要编造不存在的接口或文件。下面是与本机环境和项目约定相关的背景资料，"
        "请把它们当作已知事实：\n\n" + filler[:6000]
    )
    msgs = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": "写一个 Python 脚本：扫描指定目录下所有 .log 文件，按小时统计 ERROR/WARN 数量，"
                                    "输出 CSV，并支持 --since 时间过滤；要求处理大文件时分块读取、有进度条、有单元测试思路。"},
    ]
    r = chat_stream(msgs, 1500)
    show("agent_3k_out1.5k", r); results["agent_3k_out1.5k"] = r

    # 3) agent-like long output (~3k tokens), similar to pi's long generation
    msgs = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": "请详细设计一个本地日志检索工具：需求、架构、数据流、关键数据结构、索引方案、"
                                    "增量更新、错误处理、性能预估、测试计划、分阶段落地步骤。尽量具体，给出接口定义和伪代码。"},
    ]
    r = chat_stream(msgs, 3000)
    show("agent_3k_out3k", r); results["agent_3k_out3k"] = r

    # 4) multi-turn with prefix cache (turn 2 reuses turn 1 messages)
    base = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": "用三句话说明为什么数据库 WAL 能同时保证持久性和性能。"},
    ]
    r1 = chat_stream(base, 600)
    show("multi_turn_1", r1)
    history = base + [{"role": "assistant", "content": r1["text"]},
                      {"role": "user", "content": "把上面的回答改写成给初中生能看懂的版本，并补充一个比喻。"}]
    r2 = chat_stream(history, 600)
    show("multi_turn_2", r2); results["multi_turn_2"] = r2

    # 5) 20k-ish long-context doc QA
    msgs = [{"role": "user", "content": "下面是一份技术文档节选，请阅读后总结其中关于显存占用和长上下文速度的关键结论（分点，带数字）：\n\n"
                                        + filler[:30000] + "\n\n请总结上面的文档。"}]
    r = chat_stream(msgs, 512)
    show("long_doc_20k", r); results["long_doc_20k"] = r

    # 6) tool-calling request (agent/pi often sends tools)
    tools = [{
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "在服务器上执行一条 shell 命令并返回输出",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string", "description": "要执行的命令"}},
                "required": ["command"],
            },
        },
    }, {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "读取指定路径的文本文件",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "start": {"type": "integer"}, "end": {"type": "integer"}},
                "required": ["path"],
            },
        },
    }]
    msgs = [
        {"role": "system", "content": "你是一个 coding agent，可以使用工具。需要查信息时调用工具。"},
        {"role": "user", "content": "看一下 /var/log/nginx/error.log 最近 50 行里有没有 upstream timeout，然后告诉我前三个不同错误的时间。"},
    ]
    r = chat_stream(msgs, 800, tools=tools)
    show("tools_request", r); results["tools_request"] = r

    out = {k: {kk: vv for kk, vv in v.items() if kk != "text"} for k, v in results.items()}
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", f"wall_{TAG}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

if __name__ == "__main__":
    main()
