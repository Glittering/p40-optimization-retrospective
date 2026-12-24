#!/bin/bash
# Qwen4-35B-A3B (unsloth UD-IQ4_XS) — P40 24G 实测最优配置
#
# 需要 llama.cpp b12977 或更新 (b12858 不认识 qwen4 的 pre-tokenizer)
#   /mnt/sdc_disk/program/llama-b13681/   ← 2026-12-24 起统一用 b13681
#
# b13681 vs b12977 A/B (2026-12-24, 同一配置 -c 248320):
#   prefill 200/8K/24K: +24% / +8% / +2%
#   decode  200/8K/24K: -4% / +4% / +4%   (短上下文略降，中长上下文更快)
#   显存 23461 -> 22459 MiB，加载 247s；日志会报 Flash Attention over K/V rows、
#   direct depthwise conv "not supported, set to disabled"（P40 无该融合，自动回退，无碍）
#
# 布局: 00001 分片(20.5G 主干) 在机械盘 /mnt/sdc_disk
#       00002 分片(11.5G Engram) 在固态 /mnt/sdb_disk，用 --ple 按需读
#   → 显存不变(Engram 本来就不上卡)，省的是主机内存 10.7G
#
# 实测 (P40 24G, 2026-12-07, --ple + -lzm on):
#   显存 23557 MiB | 上下文 131072(q8_0) | tg 55.3 @0ctx / 39.8 @14K / 33.1 @25K
#   prefill 694 t/s @14K | MTP draft acceptance 0.805, mean len 1.81
# 2026-12-25 真实流量基准 bench_real_suite.py (10 类任务/chat 模板/temp1.0, 512 tok):
#   旧配置 greedy n-max3 无 -bs: 63.0~64.9 t/s (acc 0.556, mean_len 2.65)
#   新配置 probabilistic + -bs + n-max2: 68.1~70.9 t/s (acc 0.703, mean_len 2.40, step 33.8~35.2ms)
#   n-max 扫描(probabilistic+-bs): n=1 61.8 / n=2 70.9 / n=3 70.2 / n=4 63.1 t/s
#   p-min 0.25/0.45 无增益; 关 draft backend sampling 无收益; 质量由拒绝采样保证不变
#   (2026-12-24 b13681 扫描 --spec-draft-n-max: n=1 59/63.9/58.8 -> n=3 72/85/77.9 t/s,
#    短/8K/24K decode; prefill 不变; n=4/5 只再多 4~7%, 默认 n-max 3)
#   主机可用 12.5G (lzm off 时只剩 2.3G)
#
# 关键参数 -lzm on/off:
#   on  = Engram 按需从固态读，省 11G 主机内存，decode 代价 1~2%（A/B 实测）
#   off = Engram 全驻留主机内存，快 2% 但只剩 2.3G，跑 CFD 会进 swap
#
# 档位参考 (24G 显存 / 15.8G 内存):
#   UD-IQ2_XXS 21.79G  tg 57.6, 但复杂技术题会思考不收敛、正文为空
#   UD-IQ3_XXS 26.76G  tg 50.7, 显存 18735 (64K), 余量最大
#   UD-IQ4_XS  29.84G  ← 当前, 质量最好
#   UD-Q4_K_M  32.77G  跑不动: -ngl 只能 38, dio 模式主机内存不够,
#                      mmap 模式 prefill 0.32 t/s (已删除)
#
# 上下文档位 (含 MTP + 视觉, 实测显存):
#   q8_0 KV: -c 524288 -> 23881 MiB (当前, 余 ~695 MiB)
#   f16  KV: -c 248320 -> 22601 MiB
#   (旧记录: q8_0 65536 -> 21833 | 131072 -> 23557)
#
# 2026-12-24 新发现: QSA 层需要 CUDA flash-attn 支持 kv_rows 行列表才会走稀疏
# top-k 路径; P40 原版只给 Turing+ 开了 kv_rows, 导致退回 dense mask, 上下文越长越慢。
# 已在 fattn.cu / fattn-tile.cuh 为 Pascal 打开 tile 的 kv_rows 支持 (见 tuning patch):
#   48k  prefill 497.8 -> 784.6 t/s, decode 74.90 -> 86.65
#   200k prefill 177.9 -> 615.8 (q8), decode 42.72 -> 73.39 (q8)
#   480k prefill 527.9 t/s, decode 57.19 t/s (q8, -c 524288)
# 现在 q8_0 KV 反量化成本被稀疏注意力盖住, 与 f16 几乎无差别:
#   48k: f16 784.6/86.65 vs q8_0 768.1/86.38; 短上下文 94.69 vs 94.26 t/s
#   => 改用 q8_0 KV 并把上下文开到 512K (稠密旧 A/B 的 "q8 慢 29~51%" 已作废)
#
# 旧记录（2026-12-07 稠密路径 A/B）:
#   0ctx    q8_0 55.3 / f16 54.2   (-2%)
#   14K     q8_0 39.8 / f16 51.5   (+29%)
#   25K     q8_0 33.1 / f16 50.1   (+51%)
#
# ⚠️ 128K 下别同时跑 OpenFOAM / 下载大文件: 主机内存会紧张，一挤就进 swap，
#    tg 会从 52 掉到 5 (2026-12-04 被 simpleFoam 挤过)。
#
# ⚠️ 续行中间绝对不能放 # 开头的行：bash 会把 "反斜杠+换行" 合并成一条逻辑行，
#    行内的 # 会吞掉它后面所有参数（2026-12-07 踩过：-c/-ctk/-lm/--spec-type/
#    --api-key 全部丢失，日志表现为 "no API key is set" + blk.40 大量 unused tensor）。
#
#M=/mnt/sdc_disk/llamas/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
#M2=/mnt/sdb_disk/llama-models/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf
#  -c 112640 -np 2 --kv-unified \

L=/mnt/sdb_disk/program/src/llama.cpp-b13681/build/bin/llama-server
M=/mnt/sdb_disk/llamas/qwen4/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
M2=/home/zhao/llama-models/Qwen4-35B-A3B-ngram-BF16.gguf
P=/mnt/sdc_disk/llamas/qwen4/mmproj-F16.gguf

exec "$L" \
  -m "$M" \
  --ple "$M2" \
  --mmproj "$P" \
  --host 0.0.0.0 --port 8080 \
  -ngl 999 -fa on \
  -lzm on \
  -c 524288 -np 1 --kv-unified \
  -ctk q8_0 -ctv q8_0 \
  -b 2048 -ub 512 -t 6 -tb 6 \
  -lm dio \
  --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0.0 \
  --spec-draft-sampling probabilistic --backend-sampling \
  --jinja \
  --api-key YOUR_API_KEY \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 0.0
