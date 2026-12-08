# ARM vs PPU 全场景结果分析

生成时间：2026-12-08  
数据文件：`bench-arm-ppu.json`  
对比双方：

- ARM：`195.121.9.25`，Kunpeng 950，Ascend NPU
- PPU：`localhost.localdomain`，ZW-M890P

> 本文所有倍数统一为 **ARM/PPU 性能倍数**。  
> `>1` 表示 ARM 更快，`<1` 表示 PPU 更快。

---

## 1. 测试命令与环境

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

### 对齐情况

| 项 | ARM | PPU |
|---|---|---|
| CPU 逻辑核 | 368-383（16 个） | 240-255（16 个） |
| NUMA | 最后一个 | 最后一个 |
| agent worker | 16 | 16 |
| link CPU | 368-371（4 个） | 240-243（4 个） |
| C 场景 iters | 50 | 50 |
| 设备 | NPU3 | 物理 PPU7 → 逻辑 0 |
| 数据版本 | 同一版代码 | 同一版代码 |

---

## 2. 每个场景做了什么、怎么测

### 2.1 dataloader

**做了什么：**

- 预生成 `n*c` 条 packed 记录；
- 每条记录：`u32 ntok + varint token + u32 CRC`；
- 每轮取 `n` 条，做 varint decode、CRC 校验、pad/collate 到 `ids/mask`。

**怎么测：**

```bash
--scene dataloader --n 8 --c 64 --h 128 --w 128
```

单核执行，`iters=50`；计时窗口只包含 decode + 校验 + collate，不包含磁盘 IO。

**看什么：**

- `rate_mbs`：packed 字节吞吐；
- `units_s`：batches/s；
- `checksum`：C 确定性场景，两边必须一致。

### 2.2 preprocess

**做了什么：**

```text
NHWC fp32 → NCHW fp16
```

即 Host 侧 layout 转换 + dtype cast。

**怎么测：**

```bash
--scene preprocess --n 8 --c 64 --h 128 --w 128
```

单核执行，`iters=50`；输入是固定生成的 Host 数据。

**看什么：**

- `rate_mbs`：输入字节吞吐；
- `ipc` / `miss_rate` / `mhz`：解释为什么快慢；
- `checksum`：确定性场景，两边应一致。

### 2.3 tokenize

**做了什么：**

- 对 `n` 个文档做 BPE encode；
- 每个文档大小约 `h*w`；
- 统计 token 数和首尾校验。

**怎么测：**

```bash
--scene tokenize --n 8 --h 128 --w 128
```

单核执行，`iters=50`；语料固定，属确定性场景。

**看什么：**

- `rate_mbs`：输入语料吞吐；
- `units_s`：tokens/s；
- 这是 serving/Agent 的 prompt encode 路径。

### 2.4 agent

**做了什么：**

每个 worker 模拟一个会话：

```text
BPE encode prompt
→ decode c 步
→ 每步流式读共享权重
→ 写本会话 KV
```

**怎么测：**

```bash
--scene agent --cpu-range 368-383 --n 16 --c 64 --h 128 --w 128
```

16 个逻辑核、16 个 worker；`iters=50`；所有会话共享同一份只读权重。

**看什么：**

- `rate_mbs`：名义共享权重读吞吐；
- `units_s`：tokens/s；
- `cpu_util`：多线程是否真的在跑；
- 两边 worker 数必须一致。

### 2.5 numpy-compute

**做了什么：**

纯 NumPy 计算：

```text
matmul
add / mul / exp / tanh
sum
```

**怎么测：**

```bash
--scene numpy-compute --ops matmul,add,mul,exp,tanh,sum \
  --matrix 2048 --elements 16777216 --cpu-range 368-383
```

- matmul：2048×2048 方阵；
- elementwise/reduction：16M 元素；
- 线程数 = CPU 范围大小。

**看什么：**

- `rate_mbs` / `units_s` / `gflops`；
- 不同算子的线程扩展和 BLAS 后端差异。

### 2.6 codec

**做了什么：**

真实业务编解码：

| codec | 内容 |
|---|---|
| base64 | 编码/解码 |
| gzip | 压缩/解压 |
| zstd | 压缩/解压 |
| tar.gz | 打包/解包 |
| video | ffmpeg 编解码 |

**怎么测：**

```bash
--scene codec --codec <name> --size 128M
```

- base64 用多进程分块；
- gzip/zstd/tar 用实际库；
- video 用固定 2 秒 1280×720。

**看什么：**

- `rate_mbs`；
- `threads`；
- `size_bytes` / `archive_bytes`；
- 不同 codec 不能互相平均。

### 2.7 h2d / d2h 多 size

**做了什么：**

对每个 size 做一次 Host→Device 或 Device→Host 拷贝：

```text
1K / 32K / 512K / 32M / 512M
```

**怎么测：**

```bash
--scene h2d --sizes 1K,32K,512K,32M,512M --cpu-range 368-371
--scene d2h --sizes 1K,32K,512K,32M,512M --cpu-range 368-371
```

C 实现，真实 `aclrtMemcpy` / `hggcMemcpy` / `cudaMemcpy`；每个 size 录一条。

**看什么：**

- `rate_mbs`：拷贝带宽；
- `size_bytes`：区分 size；
- `host_mem`：pinned；
- 不同 size 不能平均。

### 2.8 pinned

**做了什么：**

测 pinned / pageable 主机内存的：

```text
alloc
free
h2d
d2h
```

**怎么测：**

```bash
--scene pinned --mode both --host-mem pinned --sizes 1K,32K,512K,32M,512M
```

**看什么：**

- `mode`：alloc / free / copy；
- `direction`：h2d / d2h；
- `host_mem`：pinned / pageable；
- alloc/free 和 copy 必须分开看。

> 这轮 `pinned` 的 h2d/d2h 数据有异步/同步问题，本文不做结论。

### 2.9 torch-ops

**做了什么：**

对 top20 算子、每个 2 个典型 shape，在设备上执行：

```text
输入已经在 device
→ host 下发
→ device 执行
→ sync
```

**怎么测：**

```bash
--scene torch-ops --backend npu/ppu --ops <top20> --device <id>
```

- 输入/权重在计时前已放到设备；
- **不包含 H2D/D2H**；
- 每个 run 记录 `host_dispatch_us`、`device_span_us`、`sync_us`、`e2e_us`。

**本文只看 host 下发时间**，即 `host_dispatch_us`。

### 2.10 graph-layers

**做了什么：**

对四种不重复模型块做 graph capture + replay：

```text
transformer
cnn
mlp
attention
```

**怎么测：**

```bash
--scene graph-layers --graph-block <block> --batch-size 1 --seq-len 512 --dim 1024 --heads 8
```

- 先 capture 一次；
- 计时只做 graph replay + sync；
- 记录 `graph_mode`：`npu-graph` / `cuda-graph` / `eager-fallback`。

**看什么：**

- `units_s`：graphs/s；
- `seconds`；
- 只和同 block/shape 的 graph 比。

### 2.11 pipeline

**做了什么：**

对 top20 每个算子做完整往返：

```text
H2D 激活
→ 设备算子
→ D2H 输出
→ sync
```

权重预加载，只有激活/索引走 H2D。

**怎么测：**

```bash
--scene pipeline --backend npu/ppu --ops <top20>
```

**状态：**

这轮 pipeline 的 H2D/D2H 阶段计时仍有分配/pageable/同步问题，本文**不做 pipeline 结论**，等修复后再分析。

### 2.12 speccpu

SPEC CPU 2017 单独运行，不进 `all-v2`。本轮命令未包含 SPEC，本文不分析。

---

## 3. CPU 结果

| 场景 | ARM MB/s | PPU MB/s | ARM/PPU 性能倍数 |
|---|---:|---:|---:|
| dataloader | 28,513.7 | 28,337.1 | **1.006×** |
| preprocess | 1,075.2 | 2,051.6 | **0.524×** |
| tokenize | 208.8 | 190.2 | **1.098×** |
| agent（16 worker） | 60,479.0 | 63,139.3 | **0.958×** |
| **单核 CPU 总分** | **80.8** | **96.6** | **0.836×** |
| **MT 分** | **95.8** | **100.0** | **0.958×** |

结论：

- PPU 单核总分约 **1.20× ARM**，主要来自 preprocess **1.91×**；
- ARM 赢 dataloader 0.6%、tokenize 9.8%；
- agent 这轮 PPU 快 4.4%，两边总体接近。

---

## 4. NumPy 结果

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

## 5. codec 结果

| codec | ARM | PPU | ARM/PPU 性能倍数 |
|---|---:|---:|---:|
| base64-encode | 383.9 | 448.5 | **0.856×** |
| base64-decode | 394.8 | 685.4 | **0.576×** |
| gzip-decode | 332.3 | 162.9 | **2.040×** |
| tar.gz-decode | 245.8 | 158.9 | **1.547×** |
| zstd-decode | 4,260.4 | 3,554.2 | **1.199×** |

- ARM 强在 gzip/tar/zstd；
- PPU 强在 base64，decode 约 **1.74×**；
- video 两边输入 size 不同，未正确配对，本文不列。

---

## 6. h2d / d2h 结果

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
- PPU 512M 约 **6.5GB/s**，大块拷贝是短板。

---

## 7. graph-layers 结果

| block | ARM | PPU | ARM/PPU 性能倍数 |
|---|---:|---:|---:|
| attention | 1,744.6 | 3,784.4 | **0.461×** |
| cnn | 1,729.3 | 3,854.8 | **0.449×** |
| mlp | 1,660.8 | 3,914.6 | **0.424×** |
| transformer | 1,392.9 | 2,054.9 | **0.678×** |

- PPU 图模式快 **1.48–2.36×**；
- 两边都是真 graph。

---

## 8. torch-ops：只看 host 下发时间

性能倍数 = PPU 下发时间 / ARM 下发时间；`<1` 表示 ARM 更慢。

`host_dispatch_us` 是：

```text
Python/torch 调用
→ dispatcher
→ 参数/状态检查
→ allocator/stream
→ 后端 launch API 返回
```

不包含设备执行和 sync。

| 算子:shape | ARM us | PPU us | ARM/PPU 性能倍数 |
|---|---:|---:|---:|
| add:16M | 29.6 | 28.5 | 0.963 |
| add:4M | 167.4 | 43.4 | 0.259 |
| avg_pool2d:1x64x112x112 | 61.4 | 21.1 | 0.344 |
| batch_norm:8x64x32x32 | 44.1 | 66.0 | 1.497 |
| cat:2048 | 72.7 | 32.2 | 0.443 |
| conv2d:1x3x224x224 | 130.1 | 97.1 | 0.746 |
| conv2d:1x64x56x56 | 55.7 | 79.1 | 1.420 |
| dropout:16M | 158.4 | 37.7 | 0.238 |
| dropout:4M | 95.7 | 40.0 | 0.418 |
| embedding:32x1024 | 63.8 | 43.4 | 0.680 |
| embedding:8x1024 | 56.5 | 44.9 | 0.795 |
| gelu:16M | 25.9 | 24.1 | 0.931 |
| gelu:4M | 55.9 | 25.5 | 0.456 |
| index_select:100k x 64 | 74.2 | 42.8 | 0.577 |
| layer_norm:32x4096 | 34.2 | 36.4 | 1.064 |
| layer_norm:8x8192 | 30.4 | 34.8 | 1.145 |
| matmul:1024 | 74.0 | 43.1 | 0.582 |
| matmul:2048 | 64.7 | 44.4 | 0.686 |
| max_pool2d:1x64x112x112 | 70.3 | 30.5 | 0.434 |
| mul:16M | 34.7 | 26.5 | 0.764 |
| mul:4M | 34.2 | 28.7 | 0.839 |
| relu:16M | 27.0 | 28.1 | 1.041 |
| relu:4M | 61.6 | 30.1 | 0.489 |
| reshape:2048 | 42.7 | 9.5 | 0.222 |
| reshape:4096 | 38.5 | 9.1 | 0.236 |
| scaled_dot_product_attention:1x8x512x64 | 151.6 | 47.2 | 0.311 |
| sigmoid:16M | 25.6 | 28.6 | 1.117 |
| sigmoid:4M | 26.6 | 30.0 | 1.128 |
| softmax:32x4096 | 31.0 | 25.1 | 0.810 |
| softmax:8x8192 | 27.9 | 23.2 | 0.832 |
| tanh:16M | 53.6 | 26.0 | 0.485 |
| tanh:4M | 57.8 | 28.4 | 0.491 |
| transpose:2048 | 12.7 | 9.7 | 0.764 |
| transpose:4096 | 38.0 | 9.5 | 0.250 |

### 下发时间汇总

| 项 | 值 |
|---|---:|
| ARM 中位数 | **54.6us** |
| PPU 中位数 | **30.0us** |
| ARM 更快的 run | **7/34** |
| PPU 更快的 run | **27/34** |
| ARM/PPU 性能倍数（中位数） | **0.55×** |
| PPU 比 ARM 快 | **1.82×** |

结论：

- PPU 下发中位数 **30.0us**，ARM **54.6us**；
- 整体 PPU 下发性能约 **1.82× ARM**；
- 但只有 27/34 个 run PPU 更低，说明差异不是所有算子都一致；
- ARM 偏高最明显的是：
  - `reshape:2048` 42.7us vs 9.5us
  - `reshape:4096` 38.5us vs 9.1us
  - `dropout:16M` 158.4us vs 37.7us
  - `transpose:4096` 38.0us vs 9.5us
  - `SDPA` 151.6us vs 47.2us
- 这说明差距主要来自 **Python/torch 调度路径和算子参数检查**，不是设备 kernel。

---

## 9. 数据质量与限制

1. **`bench-arm-ppu.json` 是旧版 compare 输出**
   - `totals` 为 `null`；
   - 部分 `points` 为 `null`；
   - 原因是旧版 missing/checksum gate；
   - 最新 compare 已修复，本文直接用 `rate_mbs` 重算。

2. **Python 随机场景 checksum 不稳定**
   - codec/numpy/torch/graph/pipeline 的 checksum 不同不代表路径不一致；
   - 最新 compare 只对确定性 C 场景做 checksum gate。

3. **torch-ops 的 `device_span_us` 在 ARM 上不可信**
   - 很多 16M/64MB 算子只有 5us；
   - 本文按要求只看 `host_dispatch_us`，不引用 ARM device_span。

4. **pipeline 未纳入结论**
   - H2D/D2H 阶段仍包含分配/pageable/同步问题；
   - 等改成预分配 pinned buffer + `copy_` + event 后再分析。

5. **单轮数据**
   - 本文是一次运行；
   - 正式结论建议 3 轮取中位数。

6. **`mul:4M` torch-ops 是 outlier**
   - E2E 与 seconds 自相矛盾；
   - 本文只使用它的 dispatch 时间，不用于总延迟分析。

---

## 10. ARM 与 PPU 的优势场景

### 10.1 优势场景总表

下表倍率仍为 **ARM/PPU 性能倍数**：

- `>1`：ARM 更快；
- `<1`：PPU 更快。

| 场景 | 优势方 | 性能倍数 | 结论 |
|---|---|---:|---|
| preprocess | **PPU** | ARM = 0.524× | PPU 约 1.91× |
| numpy matmul | **PPU** | ARM = 0.348× | PPU 约 2.87× |
| base64-encode | **PPU** | ARM = 0.856× | PPU 约 1.17× |
| base64-decode | **PPU** | ARM = 0.576× | PPU 约 1.74× |
| h2d 1K / 32K | **PPU** | ARM = 0.053× / 0.199× | PPU 约 18.9× / 5.0× |
| d2h 1K / 32K / 512K | **PPU** | ARM = 0.035× / 0.042× / 0.076× | PPU 约 28.3× / 23.9× / 13.2× |
| graph-layers | **PPU** | ARM = 0.424×–0.678× | PPU 约 1.48–2.36× |
| torch-ops 下发 | **PPU** | ARM 中位数 = 0.55× | PPU 约 1.82× |
| agent | **PPU，但差距小** | ARM = 0.958× | PPU 约 1.04× |
| gzip-decode | **ARM** | ARM = 2.040× | ARM 约 2.04× |
| tar.gz-decode | **ARM** | ARM = 1.547× | ARM 约 1.55× |
| zstd-decode | **ARM** | ARM = 1.199× | ARM 约 1.20× |
| tokenize | **ARM** | ARM = 1.098× | ARM 约 1.10× |
| numpy add / mul / tanh / sum | **ARM** | ARM = 1.125×–1.286× | ARM 约 1.13–1.29× |
| h2d 32M / 512M | **ARM** | ARM = 1.761× / 3.663× | ARM 约 1.76× / 3.66× |
| d2h 32M / 512M | **ARM** | ARM = 1.406× / 3.489× | ARM 约 1.41× / 3.49× |
| dataloader | 基本持平 | ARM = 1.006× | 差异 <1% |

### 10.2 PPU 的优势场景

#### 1. 模型 Host 预处理和矩阵计算

- `preprocess`：PPU 约 **1.91×**；
- `numpy matmul`：PPU 约 **2.87×**。

适合：

- 图像/张量 layout 转换；
- 推理前处理；
- 矩阵型 Host 计算。

PPU 的优势主要在：

- 向量化/编译后的访存路径；
- BLAS 后端；
- 多线程扩展。

#### 2. 小/中块 Host↔Device 拷贝

| size | PPU 相对 ARM |
|---|---:|
| h2d 1K | 约 **18.9×** |
| h2d 32K | 约 **5.0×** |
| d2h 1K | 约 **28.3×** |
| d2h 32K | 约 **23.9×** |
| d2h 512K | 约 **13.2×** |

适合：

- 小 batch 推理；
- 频繁的小张量搬运；
- 低延迟 serving；
- 控制面/元数据传递。

PPU 小拷贝的优势主要来自更低的固定启动开销。

#### 3. graph-layers

| block | PPU 相对 ARM |
|---|---:|
| attention | 约 **2.17×** |
| cnn | 约 **2.23×** |
| mlp | 约 **2.36×** |
| transformer | 约 **1.48×** |

适合：

- 静态 shape 的 decode；
- Transformer/CNN/MLP 的整块 replay；
- 已经把 per-op dispatch 压成 graph 的服务。

#### 4. torch-ops 下发

- ARM 下发中位数 **54.6us**；
- PPU 下发中位数 **30.0us**；
- PPU 下发性能约为 ARM 的 **1.82×**。

适合：

- PyTorch eager 模型；
- 动态 shape、无法整图 capture 的场景；
- 小算子较多的模型。

不过要注意：

- 只看下发，PPU 也不是每个算子都赢；
- ARM 在 `batch_norm`、`conv2d:1x64x56x56` 等少数算子上反超；
- 差距主要来自 Python/torch 调度路径，不是设备 kernel。

#### 5. base64 和视频

- base64-encode：PPU 约 **1.17×**；
- base64-decode：PPU 约 **1.74×**；
- video 两边 size 未正确配对，暂不作为正式结论。

适合：

- API 网关/base64 编解码；
- 视频接入和转码前置。

### 10.3 ARM 的优势场景

#### 1. 压缩/解压

| codec | ARM 相对 PPU |
|---|---:|
| gzip-decode | 约 **2.04×** |
| tar.gz-decode | 约 **1.55×** |
| zstd-decode | 约 **1.20×** |

适合：

- 日志/数据解压；
- 模型包/数据集解包；
- 以 gzip/tar 为主的 ETL 路径。

ARM 的优势主要来自通用整数/分支密集代码和压缩库的成熟优化。

#### 2. 大块 Host↔Device 拷贝

| size | ARM 相对 PPU |
|---|---:|
| h2d 32M | 约 **1.76×** |
| h2d 512M | 约 **3.66×** |
| d2h 32M | 约 **1.41×** |
| d2h 512M | 约 **3.49×** |

适合：

- 大模型权重加载；
- 大 batch 输入搬运；
- checkpoint 读写；
- 大张量一次性传输。

PPU 在 512M 只有约 **6.5GB/s**，而 ARM 约 **23GB/s**，这是 PPU 的明确短板。

#### 3. tokenize

- ARM 约 **1.10×** PPU。

适合：

- 长 prompt；
- 高并发 Agent 输入；
- 以 BPE encode 为主的 serving 前置。

#### 4. NumPy elementwise / reduction

| 算子 | ARM 相对 PPU |
|---|---:|
| add | 约 **1.29×** |
| mul | 约 **1.16×** |
| tanh | 约 **1.13×** |
| sum | 约 **1.13×** |

适合：

- Host 侧归一化、mask、缩放；
- 小规模逐元素计算；
- 不适合替代 matmul。

#### 5. dataloader

- ARM 约 **1.006×**，基本持平。
- 不能算明显优势，但说明 ARM 在 decode/collate 路径上不落后。

### 10.4 选型建议

| 目标 | 建议 |
|---|---|
| 模型推理/训练主路径 | **PPU**：matmul、graph、preprocess、低延迟下发 |
| 小 batch / 低延迟 serving | **PPU**：小拷贝和 graph replay 更强 |
| 大模型权重加载 | **ARM**：32M/512M 拷贝明显更强 |
| 日志/数据压缩解压 | **ARM**：gzip/tar/zstd 更强 |
| 长 prompt / Agent encode | **ARM 略优**，但差距只有约 10% |
| Host 矩阵计算 | **PPU**：matmul 约 2.87× |
| Host 逐元素计算 | **ARM**：add/mul/tanh/sum 约 1.13–1.29× |
| 混合部署 | ARM 负责压缩、tokenize、大块搬运；PPU 负责 matmul、graph、预处理 |

### 10.5 一句话总结

- **PPU 强在“算”和“小步快跑”**：preprocess、matmul、graph、小拷贝、torch 下发；
- **ARM 强在“搬”和“压缩”**：gzip/tar/zstd、32M/512M 大块 H2D/D2H、tokenize、Host elementwise；
- 两者不是简单替代关系，**混合部署比单卡通吃更合理**。

---

## 11. 总结

- **CPU 单核总分：PPU 96.6 vs ARM 80.8，PPU 约 1.20×**；
- **agent：PPU 约快 4%，基本接近**；
- **NumPy matmul：PPU 约 2.87×**；
- **ARM 强在 gzip/tar/zstd 和 32M/512M 大块拷贝**；
- **PPU 强在小/中块 h2d/d2h、base64、graph 和 torch-ops 下发**；
- **torch-ops 只看下发：PPU 中位数 30.0us vs ARM 54.6us，PPU 下发性能约 1.82× ARM**；
- **pipeline 暂不做结论**。
