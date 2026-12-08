# ARM vs PPU 最新测试汇总表

数据来源：最新一轮 ARM / PPU `all-v2` 全场景测试。  
硬件信息复用同一对服务器。

> 表中倍率统一为 **ARM/PPU 性能倍数**：  
> `>1` 表示 ARM 更快，`<1` 表示 PPU 更快。  
> 只看最新测试数据；历史 `launch` / `dispatch` / `graph` / `operator` 不再混入结果。

---

## 1. 最新测试命令

### ARM

```bash
./run.sh all-v2 \
  --backend ascend \
  --device 3 \
  --cpu-range 368-383 \
  --agent-range 368-383 \
  --link-range 368-371 \
  --iters 50 \
  --outdir /home/h00842601/bench-arm-cmp
```

### PPU

```bash
CUDA_VISIBLE_DEVICES=7 ./run.sh all-v2 \
  --backend ppu \
  --device 0 \
  --cpu-range 240-255 \
  --agent-range 240-255 \
  --link-range 240-243 \
  --iters 50 \
  --outdir /home/s30027115/bench-ppu-cmp
```

对齐情况：

| 项 | ARM | PPU |
|---|---|---|
| CPU 逻辑核 | 368-383（16 个） | 240-255（16 个） |
| NUMA | 最后一个 | 最后一个 |
| agent worker | 16 | 16 |
| link CPU | 368-371（4 个） | 240-243（4 个） |
| C 场景 iters | 50 | 50 |
| 设备 | NPU3 | 物理 PPU7 → 逻辑 0 |

---

## 2. 当前场景定义

| 场景 | kind | 测什么 | 主要单位 | 用显卡 | 最新测试状态 |
|---|---|---|---|---|---|
| `speccpu` | `spec` | SPEC CPU 2017 真实 benchmark | `spec_score` | 否 | 未包含在 all-v2，本轮无数据 |
| `dataloader` | `cpu` | 内存态 varint decode + pad/collate | `batches/s` | 否 | 已测 |
| `h2d` | `copy` | Host → Device 真实拷贝，多 size | `copies/s`、`MB/s` | 是 | 已测 |
| `d2h` | `copy` | Device → Host 真实拷贝，多 size | `copies/s`、`MB/s` | 是 | 已测 |
| `preprocess` | `cpu` | NHWC fp32 → NCHW fp16 | `samples/s`、`MB/s` | 否 | 已测 |
| `tokenize` | `cpu` | 稳态 BPE encode（单核） | `tokens/s`、`MB/s` | 否 | 已测 |
| `agent` | `mt` | 多会话 serving 微观模型 | `tokens/s`、`MB/s` | 否 | 已测 |
| `numpy-compute` | `compute` | matmul / elementwise / reduction | `MB/s`、`gflops` | 否 | 已测 |
| `codec` | `codec` | base64 / gzip / zstd / tar / video | `MB/s` | 否 | 已测 |
| `pinned` | `copy` | pinned/pageable 的 alloc/free/h2d/d2h | `us`、`MB/s` | 是 | 已测，但数据质量不足 |
| `pipeline` | `operator` | top20 每个算子的 H2D → kernel → D2H | `us`、`MB/s` | 是 | 已测，但阶段计时仍有问题 |
| `torch-ops` | `torch` | top20 设备内算子，带 dispatch/device/sync | `MB/s`、`us` | 是 | 已测 |
| `graph-layers` | `graph` | transformer/cnn/mlp/attention 整图 replay | `graphs/s` | 是 | 已测 |

### 已移除的旧场景

| 旧场景 | 状态 | 当前替代 |
|---|---|---|
| `launch` | 已从 CLI/registry 移除 | `torch-ops` 的 host 下发 |
| `dispatch` | 已移除 | `torch-ops` / `pipeline` 的下发阶段 |
| `graph` | 已移除 | `graph-layers` |
| `operator` | 已移除 | `pipeline` |

旧场景的历史数据不再放入本表。

---

## 3. 硬件与软件环境

| 项 | ARM | PPU |
|---|---|---|
| CPU | Kunpeng 950 7592C @ 2.3GHz | Hygon C86-4G（OPN: 7490） |
| 架构 | aarch64 | x86_64 |
| sockets | 2 | 2 |
| cores/socket | 96 | 64 |
| threads/core | 2（SMT） | 2（SMT） |
| 逻辑 CPU | 384 | 256 |
| NUMA | 4 | 8 |
| L1/L2 | 未采集 | 未采集 |
| L3 | 约 546MiB（559104KB） | 16MiB |
| 内存总量 | 约 2261GiB | 1507GiB |
| 可用内存 | 约 2228GiB（98% free） | 1462GiB（97% free） |
| DIMM | 24 × 96GB | 24 × 64GB |
| 内存类型/配置速率 | DDR5-5600 / 5600 MT/s | DDR5-5600 / 4400 MT/s |
| 通道 | 24 条，2 socket，约 12 通道/socket | 24 条，2 socket，12 通道/socket |
| 频率 | max 2300 / min 1200MHz，governor=performance | max 未暴露；实测约 3015MHz |
| OS / 内核 | openEuler 24.03 LTS-SP3 / 6.6.0 | Alibaba Cloud Linux V3 / 5.10.134 |
| glibc / gcc | 2.38 / gcc 12.3.1 | 2.32 / gcc 10.2.1 |
| build.native | FALSE | FALSE |

---

## 4. 总分

| 项 | PPU | ARM | ARM/PPU 性能倍数 |
|---|---:|---:|---:|
| CPU 单核总分（dataloader/preprocess/tokenize） | **96.6** | **80.8** | **0.836×** |
| MT 总分（agent） | **100.0** | **95.8** | **0.958×** |

结论：

- PPU CPU 单核总分约 **1.20× ARM**；
- agent 基本持平，PPU 约 **1.04×**；
- CPU 差距主要来自 `preprocess`。

---

## 5. CPU 场景结果

| 场景 | ARM | PPU | ARM/PPU 性能倍数 | 单位 |
|---|---:|---:|---:|---|
| dataloader | 28,513.7 | 28,337.1 | **1.006×** | MB/s |
| preprocess | 1,075.2 | 2,051.6 | **0.524×** | MB/s |
| tokenize | 208.8 | 190.2 | **1.098×** | MB/s |
| agent（16 worker） | 60,479.0 | 63,139.3 | **0.958×** | MB/s |

解读：

- `dataloader`：基本持平；
- `preprocess`：PPU 约 **1.91×**；
- `tokenize`：ARM 约 **1.10×**；
- `agent`：PPU 约 **1.04×**，差距很小。

---

## 6. NumPy 结果

| 算子 | ARM | PPU | ARM/PPU 性能倍数 |
|---|---:|---:|---:|
| matmul | 1,029.1 | 2,958.1 | **0.348×** |
| add | 19,942.0 | 15,511.9 | **1.286×** |
| mul | 17,521.8 | 15,176.2 | **1.155×** |
| exp | 2,398.1 | 2,511.8 | **0.955×** |
| tanh | 2,888.4 | 2,568.3 | **1.125×** |
| sum | 15,456.4 | 13,742.7 | **1.125×** |

- matmul：PPU 约 **2.87×**；
- add/mul/tanh/sum：ARM 强 **1.13–1.29×**；
- exp 基本持平。

---

## 7. codec 结果

| codec | ARM | PPU | ARM/PPU 性能倍数 |
|---|---:|---:|---:|
| base64-encode | 383.9 | 448.5 | **0.856×** |
| base64-decode | 394.8 | 685.4 | **0.576×** |
| gzip-decode | 332.3 | 162.9 | **2.040×** |
| tar.gz-decode | 245.8 | 158.9 | **1.547×** |
| zstd-decode | 4,260.4 | 3,554.2 | **1.199×** |
| video-decode / encode | 输入 size 不配对 | 输入 size 不配对 | 不比较 |

- ARM 强在 gzip/tar/zstd；
- PPU 强在 base64，decode 约 **1.74×**。

---

## 8. h2d / d2h 多 size 结果

### h2d

| size | ARM | PPU | ARM/PPU 性能倍数 |
|---|---:|---:|---:|
| 1K | 4.89 | 92.96 | **0.053×** |
| 32K | 497.6 | 2,498.7 | **0.199×** |
| 512K | 10,725.8 | 11,239.3 | **0.954×** |
| 32M | 25,062.6 | 14,228.4 | **1.761×** |
| 512M | 23,909.5 | 6,527.0 | **3.663×** |

### d2h

| size | ARM | PPU | ARM/PPU 性能倍数 |
|---|---:|---:|---:|
| 1K | 3.29 | 93.19 | **0.035×** |
| 32K | 114.9 | 2,751.2 | **0.042×** |
| 512K | 1,357.2 | 17,876.1 | **0.076×** |
| 32M | 24,760.3 | 17,611.5 | **1.406×** |
| 512M | 22,565.3 | 6,467.9 | **3.489×** |

结论：

- 小/中块：PPU 明显强；
- 32M/512M：ARM 强 **1.4–3.7×**；
- PPU 512M 约 **6.5GB/s**，大块拷贝是明确短板。

---

## 9. graph-layers 结果

| block | ARM | PPU | ARM/PPU 性能倍数 |
|---|---:|---:|---:|
| attention | 1,744.6 | 3,784.4 | **0.461×** |
| cnn | 1,729.3 | 3,854.8 | **0.449×** |
| mlp | 1,660.8 | 3,914.6 | **0.424×** |
| transformer | 1,392.9 | 2,054.9 | **0.678×** |

- PPU 图模式快 **1.48–2.36×**；
- 两边都是真 graph。

---

## 10. torch-ops 结果

最新 `torch-ops` 包含 **20 个算子、34 个 shape run**，不是 5 个。

### 总体

| 项 | 值 |
|---|---:|
| 算子数 / run 数 | 20 / 34 |
| PPU 更快的 run | **33 / 34** |
| ARM 更快的 run | **1 / 34** |
| 下发中位数 ARM | **54.6us** |
| 下发中位数 PPU | **30.0us** |
| 下发性能倍数（ARM/PPU） | **0.55×** |
| 即 PPU 下发约 | **1.82×** |
| rate 几何平均（ARM/PPU） | **0.234×** |

### 代表算子

| 算子:shape | ARM MB/s | PPU MB/s | ARM/PPU 性能倍数 |
|---|---:|---:|---:|
| add:4M | 284,395 | 1,185,630 | **0.240×** |
| add:16M | 1,193,039 | 1,649,442 | **0.723×** |
| matmul:1024 | 53,288 | 201,170 | **0.265×** |
| matmul:2048 | 175,385 | 149,827 | **1.171×** |
| softmax:32x4096 | 5,941 | 37,645 | **0.158×** |
| reshape:4096 | 473,012 | 9,732,800 | **0.049×** |
| transpose:4096 | 472,546 | 9,115,637 | **0.052×** |
| SDPA:1x8x512x64 | 12,540 | 36,051 | **0.348×** |

结论：

- PPU 在 33/34 个 run 上更快；
- ARM 只在 `matmul:2048` 上略快（1.17×）；
- 差距主要来自 **sync/调度**，不是 kernel：
  - ARM sync 中位数约 **631us**；
  - PPU sync 中位数约 **14us**；
- `mul:4M` 是 outlier，不建议单独使用。

---

## 11. 不纳入结论的数据

### pinned

`pinned` 的 h2d/d2h 仍存在异步拷贝未正确同步的问题，不能用于 ARM/PPU 正式对比。

### pipeline

pipeline 的 H2D/D2H 阶段仍包含分配/pageable/同步问题，导致：

- PPU `add:16M` D2H 出现 42ms 级；
- ARM `transpose:4096` D2H 出现 25ms 级；
- 与 C 的 h2d/d2h 明显不一致。

因此 pipeline 的 total/rate 暂不纳入结论，等修复后再分析。

### speccpu

本轮 `all-v2` 不包含 SPEC，且 x86 train 仍有 `Unknown flags` 导致 INVALID；SPEC 数据暂不纳入本表。

---

## 12. 一分钟结论

- **CPU 单核：PPU 96.6 vs ARM 80.8，PPU 约 1.20×**；
- **MT / agent：PPU 100 vs ARM 95.8，基本持平**；
- **preprocess：PPU 约 1.91×**；
- **tokenize：ARM 约 1.10×**；
- **NumPy matmul：PPU 约 2.87×**；
- **gzip/tar/zstd：ARM 约 1.2–2.0×**；
- **h2d/d2h：小/中块 PPU 强，32M/512M ARM 强 1.4–3.7×**；
- **graph-layers：PPU 快 1.48–2.36×**；
- **torch-ops：PPU 33/34 个 run 更快，下发中位数 30.0us vs 54.6us**；
- **pipeline / pinned / speccpu 暂不纳入结论**。
