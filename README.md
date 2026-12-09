# TensorRT-LLM 单卡推理性能实验

在一张 NVIDIA L40S 上运行 Qwen2.5-1.5B-Instruct，研究两个服务端问题：32 个请求同时到达时，用户为什么会等五秒才看到第一段文字？把模型从 BF16 量化到 FP8，能对吞吐、等待时间和回答产生多大影响？

推理服务使用 NVIDIA TensorRT-LLM 1.2.0 的 PyTorch 后端。仓库收录项目的 Python 压测和计时代码、FP8 校准与对照实验、GPU 监控工具，以及单卡实测数据。[复现步骤](RUN.md) · [上游推理框架](https://github.com/NVIDIA/TensorRT-LLM/tree/v1.2.0) · [模型权重](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)

## 批大小如何影响首段延迟

固定模型和输入，在六档客户端并发下分别测试服务端批大小上限 4、8、16。下表取同一档 **16 个请求同时到达** 的结果。输出吞吐统计整个服务每秒生成的 token 数。首段延迟（TTFT）从客户端发出请求计到看到第一段回复，P95 表示第 95 百分位。

| 服务端批大小上限 | 输出吞吐（token/s） | 首段延迟 P95（ms） |
|---:|---:|---:|
| 4 | 670.99 | 2325.29 |
| 8 | 1320.44 | 819.27 |
| 16 | 2639.29 | 54.90 |

为定位等待发生在哪一步，另用批大小 4 重测并发 4 和 32，各做三轮，并逐请求匹配服务端时间戳。并发 32 时，客户端首段延迟 P95 为 **5.27 秒**。取引擎 P95 居中的一轮，对应的实际请求在引擎内耗时 5238.63 ms，其中 5219.62 ms 花在首次调度前（99.6%），从首次调度到产生首个 token 用了 19.01 ms。首次调度前的计时也包括引擎准备工作。并发 4 的对应请求，调度后到首个 token 用了 18.71 ms。[分档数据](results/configuration.md) · [服务端计时汇总](results/scheduling/summary.txt) · [逐请求记录](results/scheduling/)

## KV Cache、上下文与显存

KV Cache 保存历史 token 的注意力键和值，供生成后续 token 时复用。将空闲显存分配给 KV Cache 的比例从 0.5 降到 0.25 后，正式缓存池从 19.95 GiB 降到 9.98 GiB。对照重放相同输入，在单请求、1536 个输入 token、128 个输出 token 的条件下，两组首段延迟中位数分别为 33.31 和 33.19 ms。

上下文长度限制会直接影响单个请求。将上限从 2048 调到 1024，输入 960 个 token 并申请再生成 128 个时，实际输出从 128 缩短到 64。输入本身达到 1536 个 token 时，上限 1024 的服务返回 HTTP 400。[配置与实测对照](results/configuration.md)

## FP8 量化带来的变化

用 NVIDIA Model Optimizer 在 24 条本地对话（1541 个 token）上校准 FP8 模型，权重文件从 2.8754 GiB 缩小到 1.6553 GiB。以 BF16 为基线，在批大小 4、每请求 68 个输入 token 和 128 个输出 token 下成对测试六档并发。FP8 输出吞吐达到 BF16 的 **1.47–1.53 倍**。并发 4 时，每生成一个后续 token 的耗时中位数（TPOT）从 5.62 ms 降到 3.59 ms。六道固定问答中两者均答对五道：FP8 答对了 BF16 做错的配送分类题，却在 BF16 答对的人数比较题上给出错误组名。[成对压测结果](results/precision/comparison.txt) · [逐轮记录与请求配置](results/precision/)

![L40S 上 Qwen2.5-1.5B-Instruct 的 BF16 与 FP8 吞吐和延迟实测](results/quant-throughput-latency.png)

## 如何使用本仓库

- 复现实验，从创建 BF16 服务到验证 FP8 性能，按 [运行指南](RUN.md) 顺序操作。推理和校准在 Linux GPU 服务器上运行，阅读实测结果无需 GPU。
- 查看实验实现，依次阅读 [流式并发测量](scripts/stream_batch_probe.py)、[服务端计时探针](scripts/queue_timing_probe.py) 和 [FP8 成对性能对照](scripts/quant_performance.py)。
- 观察整卡显存、GPU 活跃度、功耗和温度，可使用 [GPU 监控与初步压测脚本](profiling/)。板卡级采样反映设备活动情况，判断具体算子的瓶颈需要进一步测量。
