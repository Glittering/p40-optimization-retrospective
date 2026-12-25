#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Agent-like workload benchmark (multi-k prompt, long answers, multi-turn cache reuse)."""
import json, os, sys, time
import bench_wall as bw

TAG = sys.argv[2] if len(sys.argv) > 2 else "agent"
HERE = os.path.dirname(os.path.abspath(__file__))
filler = bw.load_filler(40000)
sys_prompt = (
    "你是一个严谨的编程助手，运行在用户的本地开发环境里。回答时先分析再给结论，代码要完整可运行，"
    "涉及取舍时说明理由。不要编造不存在的接口或文件。下面是与本机环境和项目约定相关的背景资料，"
    "请把它们当作已知事实：\n\n" + filler[:6000]
)

def main():
    res = {}
    base = [{"role": "system", "content": sys_prompt}]

    # T1: long-form design answer after a 4k-token prompt (cold prefill)
    msgs = base + [{"role": "user", "content":
        "请详细设计一个本地日志检索工具：需求、架构、数据流、关键数据结构、索引方案、"
        "增量更新、错误处理、性能预估、测试计划、分阶段落地步骤。尽量具体，给出接口定义和伪代码。"}]
    r = bw.chat_stream(msgs, 1500)
    t1_text = r["text"]
    bw.show("T1_design_1.5k", r); res["T1"] = {k: v for k, v in r.items() if k != "text"}

    # T2: code generation, prefix cache hit on system prompt
    msgs2 = base + [{"role": "user", "content":
        "写一个 Python 脚本：扫描指定目录下所有 .log 文件，按小时统计 ERROR/WARN 数量，"
        "输出 CSV，并支持 --since 时间过滤；要求处理大文件时分块读取、有进度条，并说明怎么补单元测试。"}]
    r = bw.chat_stream(msgs2, 1200)
    bw.show("T2_code_1.2k", r); res["T2"] = {k: v for k, v in r.items() if k != "text"}

    # T3: follow-up in T1 conversation, prefix mostly cached (~4k+ ctx)
    msgs3 = msgs + [{"role": "assistant", "content": t1_text},
                    {"role": "user", "content":
                     "针对你上面方案里的索引部分，给出更细的数据结构和查询流程，约 600 字即可。"}]
    r = bw.chat_stream(msgs3, 700)
    bw.show("T3_followup_0.7k", r); res["T3"] = {k: v for k, v in r.items() if k != "text"}

    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", f"agent_{TAG}.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

if __name__ == "__main__":
    main()
