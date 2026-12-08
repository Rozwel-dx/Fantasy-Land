# ARM vs PPU 场景与结果汇总表

数据来源：此前 ARM / PPU 全场景对比结果。  
使用服务器：同一对 ARM / PPU 机器。

> 本文的 `ARM/PPU 倍率` 是 **性能倍数**：  
> `>1` 表示 ARM 更快，`<1` 表示 PPU 更快。  
> `points` 是每个场景内的相对分，不是绝对性能。

---

## 1. 场景定义

| 场景 | kind | 测什么 | 主要单位 | 用显卡 | 当前状态 |
|---|---|---|---|---|---|
| `speccpu` | `spec` | SPEC CPU 2017 真实 benchmark | `spec_score` | 否 | 保留，独立运行 |
| `dataloader` | `cpu` | 内存态 varint decode + pad/collate | `batches/s` | 否 | 保留 |
| `h2d` | `copy` | Host → Device 真实拷贝 | `copies/s`、`MB/s` | 是 | 保留；当前为多 size，需 `--sizes` |
| `d2h` | `copy` | Device → Host 真实拷贝 | `copies/s`、`MB/s` | 是 | 保留；当前为多 size，需 `--sizes` |
| `preprocess` | `cpu` | NHWC fp32 → NCHW fp16 | `samples/s`、`MB/s` | 否 | 保留 |
| `launch` | `launch` | 极小真 Add 的下发开销 | `launches/s`、`us/launch` | 是 | **旧场景，已从当前 CLI 移除** |
| `dispatch` | `launch` | 64 次异步 D2D copy + 1 sync | `launches/s`、`us/launch` | 是 | **旧场景，已移除** |
| `graph` | `launch` | 64 节点 Add 图的 replay | `graph_ops/s`、`us/graph` | 是 | **旧场景，已由 `graph-layers` 替代** |
| `operator` | `operator` | 完整 Add：H2D A+B → Add → D2H | `ops/s`、`MB/s` | 是 | **旧场景，已由 `pipeline` 替代** |
| `tokenize` | `cpu` | 稳态 BPE encode（单核） | `tokens/s`、`MB/s` | 否 | 保留 |
| `agent` | `mt` | 多会话 serving 微观模型 | `tokens/s`、`MB/s` | 否 | 保留 |

### 当前新增场景（补充）

| 场景 | kind | 测什么 | 主要单位 | 用显卡 |
|---|---|---|---|---|
| `numpy-compute` | `compute` | matmul / elementwise / reduction | `elements/s`、`gflops` | 否 |
| `codec` | `codec` | base64 / gzip / zstd / tar / video | `MB/s` | 否 |
| `pinned` | `copy` | pinned/pageable 的 alloc/free/h2d/d2h | `us`、`MB/s` | 是 |
| `pipeline` | `operator` | top20 每个算子的 H2D → kernel → D2H | `us`、`MB/s` | 是 |
| `torch-ops` | `torch` | top20 设备内算子，带 dispatch/device/sync | `MB/s`、`us` | 是 |
| `graph-layers` | `graph` | transformer/cnn/mlp/attention 整图 replay | `graphs/s` | 是 |

---

## 2. 硬件与软件环境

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

## 3. 总分

| 场景 | PPU | ARM | ARM/PPU 倍率 |
|---|---:|---:|---:|
| CPU 总分（dataloader/preprocess/tokenize） | 96.0 | 80.8 | **0.842×** |
| MT 总分（agent） | 100.0 | 95.9 | **0.959×** |

解读：

- CPU 单核总分：PPU 约 **1.19×** ARM；
- MT 总分：PPU 约 **1.04×** ARM；
- 差距主要来自 `preprocess`，不是所有 CPU 场景。

---

## 4. CPU 场景结果

| 场景 | 平台 | points | rate_mbs | units/s | seconds | IPC | miss_rate | MHz | cpu_util |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| dataloader（ARM/PPU=1.002×） | PPU | 99.8 | 82,194.50 | 39,492.8 batches/s | 0.1621 | 4.533 | — | 3018.1 | 0.994 |
|  | ARM | 100.0 | 82,346.30 | 39,565.7 batches/s | 0.1618 | 5.130 | 0.0226 | 2299.6 | 0.998 |
| preprocess（ARM/PPU=0.528×） | PPU | 100.0 | 2,070.70 | 493.7 samples/s | 12.963 | 2.432 | — | 3014.7 | 0.995 |
|  | ARM | 52.8 | 1,092.60 | 260.5 samples/s | 24.568 | 0.762 | 0.6203 | 2299.7 | 0.998 |
| tokenize（ARM/PPU=1.128×） | PPU | 88.7 | 198.7 | 198,667,647 tokens/s | 0.5278 | 3.742 | 0 | 3016.3 | 0.994 |
|  | ARM | 100.0 | 224.1 | 224,082,297 tokens/s | 0.4679 | 4.889 | 0.0197 | 2299.8 | 0.998 |
| agent（ARM/PPU=0.959×） | PPU | 100.0 | 31,727.80 | 945.6 tokens/s | 433.184 | 2.978 | 0 | 3014.3 | 7.958 |
|  | ARM | 95.9 | 30,438.80 | 907.1 tokens/s | 451.528 | 3.316 | 0.0589 | 2302.6 | 7.977 |

关键点：

- `dataloader`：几乎持平；
- `preprocess`：PPU 约 **1.89×**；
- `tokenize`：ARM 约 **1.13×**；
- `agent`：PPU 约 **1.04×**，非常接近。

---

## 5. 显卡 / 设备场景结果

| 场景 | 平台 | points | rate_mbs | units/s | seconds | IPC | miss_rate | MHz | cpu_util | method | host_mem |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|---|
| h2d（ARM/PPU=1.001×） | PPU | 99.9 | 28,998.00 | 864.2 copies/s | 0.9257 | 2.472 | 0 | 3016.8 | 0.994 | — | pinned |
|  | ARM | 100.0 | 29,029.40 | 865.1 copies/s | 0.9247 | 0.899 | 0.0381 | 2173.4 | 0.040 | — | pinned |
| d2h（ARM/PPU=0.921×） | PPU | 100.0 | 33,411.60 | 995.7 copies/s | 0.8034 | 2.485 | 0 | 3016.0 | 0.994 | — | pinned |
|  | ARM | 92.2 | 30,807.70 | 918.1 copies/s | 0.8713 | 0.914 | 0.0390 | 2150.3 | 0.040 | — | pinned |
| launch（ARM/PPU=0.593×） | PPU | 100.0 | 3.866（名义） | 322,191.4 launches/s | 0.1589 | 0.890 | 0 | 3017.9 | 0.994 | add | — |
|  | ARM | 59.3 | 2.294（名义） | 191,174.4 launches/s | 0.2678 | 1.931 | 0.0085 | 2130.9 | 0.779 | add | — |
| graph（ARM/PPU=3.568×） | PPU | 28.0 | — | 380,130.8 graph_ops/s | 0.1347 | 0.841 | 0 | 3017.7 | 0.994 | add | — |
|  | ARM | 100.0 | 0 | 1,356,261.9 graph_ops/s | 0.03775 | 1.329 | 0.0007 | 2283.4 | 0.997 | add | — |
| operator（ARM/PPU=1.071×） | PPU | 93.4 | 19,680.00 | 293.3 ops/s | 2.728 | 2.397 | 0 | 3016.6 | 0.994 | add | pinned |
|  | ARM | 100.0 | 21,070.80 | 314.0 ops/s | 2.548 | 1.026 | 0.0264 | 2050.8 | 0.040 | add | pinned |
| dispatch（ARM/PPU=1.023×） | PPU | 97.8 | 17.5（名义） | 273,425.1 launches/s | 0.1873 | 0.901 | 0 | 3020.1 | 0.993 | copy | — |
|  | ARM | 100.0 | 17.9（名义） | 279,615.8 launches/s | 0.1831 | 2.057 | 0.0024 | 2209.3 | 0.998 | copy | — |

解读：

- `h2d`：基本持平；
- `d2h`：PPU 约 **1.09×**；
- `launch`：PPU 约 **1.69×**；
- `graph`：**ARM 约 3.57×**，但这是旧的 64 节点 Add graph，不是当前 `graph-layers`；
- `operator`：ARM 约 **1.07×**，差距很小；
- `dispatch`：基本持平。

---

## 6. 口径与限制

1. **`launch` / `dispatch` / `graph` / `operator` 是旧场景**
   - 当前 CLI 已移除；
   - 当前替代：
     - `launch` → `torch-ops` 下发
     - `operator` → `pipeline`
     - `graph` → `graph-layers`
     - `dispatch` → `pipeline` / `torch-ops`
   - 上表保留它们，仅用于历史对照。

2. **`h2d` / `d2h` 的当前版本是多 size**
   - 上表是历史单 size 结果；
   - 当前跑法必须带 `--sizes`；
   - 不同 size 不能平均。

3. **`rate_mbs` 不全是真实带宽**
   - `launch` / `dispatch` 的 `rate_mbs` 是名义值；
   - `graph` 的 `rate_mbs` 为 0，主要看 `graph_ops/s`。

4. **`points` 是场景内相对分**
   - 100 = 本轮该场景最快；
   - 不能把 CPU、h2d、operator 的 points 直接相加。

5. **`ARM/PPU 倍率` 方向**
   - `>1`：ARM 更快；
   - `<1`：PPU 更快。

---

## 7. 一分钟结论

- **CPU 单核：PPU 96.0 vs ARM 80.8，PPU 约 1.19×**；
- **MT / agent：PPU 100 vs ARM 95.9，几乎持平**；
- **preprocess：PPU 约 1.89×**，是 CPU 总分差距的主因；
- **tokenize：ARM 约 1.13×**；
- **h2d：持平；d2h：PPU 约 1.09×**；
- **旧 launch：PPU 约 1.69×**；
- **旧 graph：ARM 约 3.57×**，但已被 `graph-layers` 替代；
- **旧 operator：ARM 约 1.07×**，差距很小；
- **旧 dispatch：基本持平**。
