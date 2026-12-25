# Tesla P40 推理优化复盘（2026-10 ～ 2026-12）

> 对象：Tesla P40 24GB（sm_61 / Pascal / 无 Tensor Core）上的 llama.cpp 本地大模型推理  
> 主线：Qwen4-35B-A3B（GSQ-RCO IQ3_XXS）+ llama.cpp b13681 的执行层调优与长上下文修复  
> 约束：**不改量化值、不增显存、质量零变化**（用户于 2026-12-24 明确）  
> 当前部署：`-c 524288 -ctk q8_0 -ctv q8_0`，稀疏 QSA 路径，5 个 CUDA 文件的补丁，显存 23881 / 24576 MiB

这是一份“做完之后再回头看”的完整项目记录：不仅记录**改了什么、快了多少**，也记录**当时怎么判断、哪些路走不通、为什么停手、以后还能往哪走**。

---

## GitHub 仓库

| 内容 | 地址 |
|---|---|
| 本复盘项目（公开仓库；内网 IP 与本地 API key 已脱敏） | https://github.com/Glittering/p40-optimization-retrospective |
| llama.cpp 优化分支（fork of `ggml-org/llama.cpp`，基于 `1d113fe07`，3 个提交 / 5 个 CUDA 文件） | https://github.com/Glittering/llama.cpp/tree/p40-pascal-cuda-tuning |
| 上游 PR #35817（分支 `cuda-pascal-kv-rows`，只含 `fattn.cu` + `fattn-tile.cuh`，1 个提交 46+/15-） | https://github.com/ggml-org/llama.cpp/pull/35817 |

- 拉取优化分支：`git fetch https://github.com/Glittering/llama.cpp.git p40-pascal-cuda-tuning:p40-pascal-cuda-tuning`（PR 分支为 `cuda-pascal-kv-rows`）
- 或直接打补丁：`git apply patches/p40-b13681-tuning.patch`（与 fork 分支 3 个提交合计一致：`fattn/kv_rows`、`MMVQ/MoE/MMVF`、`CUDA graph`）
- PR 范围说明：按上游 `AGENTS.md`「一个 PR 只做一个逻辑改动、新贡献者同时只开 1 个 PR」，PR 只提交核心的 `kv_rows` 支持；其余两项保留在 fork 分支（其中 CUDA graph 一项与上游已有 PR #27721 重复，未重复提交）。

---

## 一分钟结论

| 指标（Qwen4 / P40） | 优化前 | 现在 | 变化 |
|---|---:|---:|---:|
| 短上下文 decode（`bench_short`） | 91.42 t/s | **95.19 t/s**（执行层调优）/ 94.26 t/s（当前 q8 部署） | **+4.1%**（调优）/ +3.1%（当前） |
| 48k prefill / decode | 497.8 / 74.90 t/s | **768.1 / 86.38 t/s**（q8_0） | **+54% / +15%** |
| 100k prefill / decode | 302.5 / 59.07 t/s | **687.8 / 77.28 t/s** | **+127% / +31%** |
| 200k prefill / decode | 177.9 / 42.72 t/s | **615.8 / 73.39 t/s** | **+246% / +72%** |
| 480k prefill / decode | 旧配置跑不动 / 极慢 | **527.9 / 57.19 t/s** | 新增能力（`-c 524288`） |
| 可用上下文 | 248,320（f16 KV） | **524,288（q8_0 KV）** | **2.11×** |
| q8_0 KV 相对 f16 KV 的速度代价 | 稠密路径下慢 29%～51% | **短上下文 -0.5%、48k -2% / -0.3%** | 结论已作废/更新为“几乎零代价” |

> ⚠️ **decode 口径**：上表 decode 为 `bench_short/long` 的**上限口径**（同一段落重复 + greedy，MTP 草稿接受率 0.98～1.00、mean len ≈ 3.9/4）。**真实对话 / agent 流量实测接受率 0.31～0.69（均值 0.55）→ decode 约 45～60 t/s（≤30k 上下文）**；200k / 480k 按同比例外推约 50 / 39 t/s（未实测）。prefill 与草稿接受率无关，表中数字有效。复核数据见 [05-效果对比 §5.10](docs/05-效果对比.md#510-真实请求口径复核2026-12-25)。 **2026-12-25 进一步调优后（§5.11）：真实多任务基准（10 类任务、chat 模板、temp 1.0）从旧配置 63–65 t/s 提到 68–71 t/s（+9%～11%）。**（该 68–71 为短 prompt 的**纯 decode**口径；加上首字/prefill、按真实 agent 请求 3~4k prompt + 1.5k 回答，**全程 45~55 t/s**，日志实测均值 48.7，见 [§5.12](docs/05-效果对比.md#512-web-界面与70-vs-全程-4550口径核对2026-12-25)；同时已把 web 聊天界面编进二进制。）

**两件决定性的事：**

1. **执行层调优（+4.1%）**：MoE matvec 行/块任务重映射、Pascal dense matvec 分块调参、BF16 matvec 块上限、Pascal 启用 CUDA graph。  
2. **为 Pascal 打通 `kv_rows` 行列表（长上下文 +15%～+246%）**：Qwen4 每 4 层有 1 层 QSA 稀疏注意力。原版 llama.cpp 只在 Turing+ 支持 `kv_rows`，P40 上融合探测失败后**静默回退到 dense mask**，注意力每 token 扫整条 cache，prefill 变 O(n²)、decode 随上下文线性变慢。补上 tile kernel 的 `kv_rows` 支持后，QSA 只读 2304 个候选 cell，**索引开销之外的速度几乎不随上下文长度下降**；同时 q8_0 KV 的反量化成本被稀疏注意力“盖住”，于是能把上下文从 248k 开到 512k。

**第三件重要的“反结论”：** 2026-12-07 曾测得“q8_0 KV 在长上下文慢 29%～51%，所以必须用 f16 KV”；2026-12-24 打通稀疏路径后，该结论被**推翻**。同一硬件、同一参数，只因为代码路径不同，结论完全相反。这是本项目最值得记住的一条方法论教训（详见 [06-反思与教训](docs/06-反思与教训.md)）。

---

## 项目结构

```text
p40-optimization-retrospective/
├── README.md                  ← 你正在读：总览 + 导航 + 核心结论
├── report.html                ← 单页可视化复盘（浏览器直接打开）
├── docs/
│   ├── 01-背景与约束.md        硬件、主机、模型、软件栈、约束与边界
│   ├── 02-方法论.md            测量口径、A/B 规则、工具链（nsys/ncu）、踩坑
│   ├── 03-优化历程.md          全过程时间线：部署层 → 引擎升级 → MTP → P0/P1/P2 → 长上下文 → kv_rows → 评估
│   ├── 04-关键技术解析.md      为什么 P40 特殊、QSA/gemm 路径、kv_rows 机制、补丁逐处说明
│   ├── 05-效果对比.md          所有实测数据（短/长上下文、f16 vs q8、MTP 扫描、历史对照）
│   ├── 06-反思与教训.md        成功/失败归因、被证伪的假设、工程与验证经验
│   ├── 07-未来方向与预期.md    剩余空间量化、方向清单（收益/风险/工作量）、停止条件
│   └── 08-附录.md              补丁清单、复现命令、失败实验全表、术语表、数据来源
├── data/
│   ├── benchmarks.csv        结构化基准数据
│   └── experiments.csv       实验台账（含失败/回退项）
├── patches/
│   └── p40-b13681-tuning.patch  已落地的 5 文件补丁（相对 b13681）
└── scripts/
    ├── bench_short.py        短上下文基准（固定 prompt，5 reps）
    ├── bench_long.py         长上下文基准（token id 精确喂入，48k/100k/200k/480k）
    ├── start-qwen4-dev.sh    当前开发/部署启动脚本（-c 524288 q8_0 KV）
    └── start-qwen4.sh        生产启动脚本（同配置）
```

**建议阅读顺序**

- 只想看结果 → [report.html](report.html) 或 [05-效果对比](docs/05-效果对比.md)
- 关心“为什么能快这么多” → [04-关键技术解析](docs/04-关键技术解析.md) → [03-优化历程](docs/03-优化历程.md)
- 想接着做优化 → [07-未来方向与预期](docs/07-未来方向与预期.md) + [06-反思与教训](docs/06-反思与教训.md)
- 要复现/回滚 → [08-附录](docs/08-附录.md) + `patches/` + `scripts/`

---

## 优化全景（一张表）

| 阶段 | 时间 | 动作 | 关键结果 |
|---|---|---|---|
| 0. 部署层调优 | 10-20 | Ornith：q8_0 KV → **f16 KV**、去 `--no-mmap`、去误用 rope-scaling、`-b 2048 -ub 512` | 51K 上下文 36.7 → 45.6 t/s（+24%）；131K `tg` 23 → 35.3（+53%） |
| 1. 多模型适配 | 10-29 ～ 11-30 | b11724 → b11951（flint）→ b12648/b12858（inkling）；`-lm dio`、`--cache-ram`、mmap/内存认知 | 每个模型的第一瓶颈往往不是 GPU 而是**版本/内存/启动参数** |
| 2. Qwen4 上线 | 12-04 ～ 12-08 | 发现 **`-lzm` 默认值致 tg 9.6 t/s**（关掉 57.3，6×）；量化档位 IQ2→IQ3→IQ4；128K 上限；q8 vs f16 KV 稠密对照 | 当时定档 IQ4_XS 128K / f16 KV 102K（后换 GSQ-RCO IQ3_XXS）；结论“f16 KV 必须”后来作废 |
| 3. 引擎升级 | 12-24 上午 | b12977 → **b13681**（同参数 A/B） | prefill 200/8K/24K +24%/+8%/+2%；decode -4%/+4%/+4% |
| 4. MTP 草稿长度扫描 | 12-24 | `--spec-draft-n-max` 1～5 逐档重启实测 | n=3 定为默认：短/8K/24K = 72/85/78 t/s（n=1 时 59/64/59） |
| 5. P0 画像 | 12-24 | nsys 剖面（n=3） | ~2400 kernel/轮，GPU busy 88%、有效带宽仅 22–25%；**延迟/发射受限，不是算力受限** |
| 6. P1 执行层调优 | 12-24 | 4 项 CUDA 改动（mmvq MoE、mmvq dense、mmvf、CUDA graph） | 短上下文 91.42 → **95.19 t/s（+4.1%）**，20+ 项尝试回退 |
| 7. P2 深入画像 | 12-24 晚 | CUDA graph 视图；469 个 MMVQ 的 src1 生产者归因 | 找到 +5～6% 机会（producer 融合 quantize），但改动大，未做 |
| 8. 长上下文基线 | 12-24 晚 | `bench_long.py` 实测最终调优版（f16 + dense QSA） | 48k 497.8/74.9；100k 302.5/59.1；200k 177.9/42.7 → **衰减严重** |
| 9. 根因定位 + `kv_rows` | 12-24 深夜 | `fattn.cu` + `fattn-tile.cuh` 两文件打通 Pascal tile `kv_rows` | 48k f16 784.6/86.65；q8 768.1/86.38；200k q8 615.8/73.39；480k 527.9/57.19 |
| 10. q8_0 KV 常态化 | 12-24 深夜 | `-c 524288 -ctk q8_0 -ctv q8_0` | 显存 23881 MiB（余 695）；上下文 2.11×，q8 速度代价≈0 |
| 11. 后续评估 | 12-25 凌晨 | nsys 48k 单步剖析；2 个 indexer 零风险实验（无效，回退） | 剩余空间上限约 +25%，需大改；决定停手 |

---

## 全部改动（5 个文件，103 行新增 / 27 行删除）

见 `patches/p40-b13681-tuning.patch`。逐文件说明见 [04-关键技术解析](docs/04-关键技术解析.md)。

| # | 文件 | 改动 | 收益 | 风险 |
|---|---|---|---|---|
| 1 | `ggml/src/ggml-cuda/mmvq.cu` | MoE 内核 `mul_mat_vec_q_moe` 行/块任务重映射；`rows_per_block` 2→4 | **+2～3 t/s**（短上下文） | 低（数值等价） |
| 2 | `ggml/src/ggml-cuda/mmvq.cu` | Pascal dense：ncols=1 的 Q6_K/Q4_K/Q5_K/IQ4_XS/Q8_0 `rpb=2`；Q6_K ncols 2..8 `rpb=4`；nwarps ncols≤4→1 | +约 0.8～1 t/s | 低 |
| 3 | `ggml/src/ggml-cuda/mmvf.cu` | Pascal BF16 matvec `max_block_size` 256→128 | +约 0.2 t/s | 低 |
| 4 | `ggml/src/ggml-cuda/ggml-cuda.cu` | Pascal 启用 CUDA graph（阈值 `< VOLTA` → `< DP4A`） | +约 0.5 t/s | 低（graph 复用 0 realloc） |
| 5 | `ggml/src/ggml-cuda/fattn.cu` + `fattn-tile.cuh` | Pascal 上为 `kv_rows` 打开 TILE kernel，打通 QSA 稀疏路径 | **长上下文 +15%～+246%**；解锁 q8_0 KV + 512K 上下文 | 中（需正确性对照，已验证） |

---

## 方法论速览（详见 docs/02）

- **一次只改一个变量**，固定 prompt、固定 token 序列（用 `/tokenize` 取 token id 精确喂入），`temperature=0`、`cache_prompt=false`、`ignore_eos=true`、`seed=1`。
- **decode 看稳态**：取 5 reps，首轮常含 CUDA graph 捕获/冷启动；差异小于 ~1% 视为噪声。
- **同时记录 prefill 与 decode**、以及 MTP 草稿接受率（接受率随 prompt 变化，横比会失真）。
- **用 nsys 找主要矛盾**（ncu 在 P40 上不可用/无权限），先看 timeline 里“时间花在哪”再动手；不要凭直觉改参数。
- **每个结论都要能证伪**：提供环境变量/开关做 A/B（如 `LLAMA_KV_ROWS_DISABLE=1`），并补正确性测试（needle-in-haystack + 两条路径对比）。
- **实验台账**：有效、无效、中性都记录具体数字，防止重复踩坑（见 `data/experiments.csv`）。
- **部署留退路**：补丁文件、`git diff` 一致性校验、旧脚本备份（`*.bak-*`）、库文件 md5、health 检查。

---

## 口径与诚实声明

- 所有延迟数字均来自本机（p40-host，P40，驱动 580.x，CUDA 12.0，llama.cpp b13681）实测；不同日期 GPU 温度/主机负载略有差异，绝对值可能漂移 ±1%。
- **decode 数字是“最乐观上限”**：`bench_short.py` / `bench_long.py` 用重复段落 + `temperature=0, top_k=1`，输出高度可预测，MTP 草稿接受率 0.98～1.00（mean len ≈ 3.9/4），decode 跑在理论上限（短上下文 ~94、48k ~86、200k ~73、480k ~57 t/s）。**真实对话 / agent 流量实测接受率只有 0.31～0.69（均值 0.55，mean len ≈ 2.7）→ decode 约 45～60 t/s（≤30k）**，长上下文按比例外推约 50（200k）/ 39（480k）。2026-12-25 用 pi/agent 流量与真实提示复核，详见 [05-效果对比 §5.10](docs/05-效果对比.md#510-真实请求口径复核2026-12-25)。随后进行真实多任务基准与解码策略再调优（probabilistic 草稿采样 + `--backend-sampling` + n-max 2），新配置 68–71 t/s，见 [§5.11](docs/05-效果对比.md#511-真实流量基准与解码策略再调优2026-12-25)。prefill 与 MTP 接受率无关，表中 prefill 数字有效。
- **q8_0 KV 与 f16 KV 不是逐 bit 等价**：q8_0 会引入量化舍入；稀疏路径与稠密路径数学等价但浮点累加顺序不同。实测 8k greedy 前缀一致、needle 答案一致，logprob 有 1e-3～6e-2 nat 级差异。若要求逐 bit 与旧配置一致，请用 f16 KV + `LLAMA_KV_ROWS_DISABLE=1`。
- 历史记录中部分中间实验（8～12 月初）来自不同模型（Ornith / Flint / Inkling / Cyber-Tiel）与不同版本；本复盘以 **Qwen4 + b13681** 为主线，其他模型只作背景与经验来源，并会明确标注。
- 当前 512K 配置显存余量约 695 MiB，再开大上下文会逼近 OOM 红线。

---

## 相关文件（原始资料索引）

| 资料 | 位置 |
|---|---|
| 原始调优记录（累计） | `~/p40-models/README-p40-b13681-cuda-tuning.txt`（服务器）、本地 `README-p40-b13681-cuda-tuning.txt` |
| 补丁 | `~/p40-models/p40-b13681-tuning.patch`（服务器）、本仓库 `patches/`；GitHub 分支 [`p40-pascal-cuda-tuning`](https://github.com/Glittering/llama.cpp/tree/p40-pascal-cuda-tuning) |
| 启动脚本 | `~/p40-models/start-qwen4-dev.sh`、`start-qwen4.sh`（旧版 `.bak-20261224-f16-248k`） |
| 源码 | `/mnt/sdb_disk/program/src/llama.cpp-b13681`（HEAD `1d113fe07`） |
| 已部署库 | `/mnt/sdc_disk/program/llama-b13681/libggml-cuda.so.1.3.0`（md5 `f39839ac…`） |
| 工作日志 | `.workbuddy/memory/2026-10-20.md` ～ `2026-12-25.md` |
| 长上下文脚本 | 服务器 `/tmp/bench_long.py`、本仓库 `scripts/bench_long.py` |

> 文档版本：2026-12-25 02:55 整理（含公开脱敏与上游 PR 链接）；数据截至 2026-12-25 凌晨最后一轮实测。
