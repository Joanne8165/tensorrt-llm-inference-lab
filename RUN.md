# 在单张 L40S 上复现推理实验

下面的命令在 **Linux 服务器宿主机的 Bash** 中执行。从包含 `scripts/` 的仓库根目录开始。服务在 Docker 内运行，客户端从宿主机通过 `127.0.0.1:8000` 发请求。保留当前终端，按顺序做实验，每次等基线服务恢复再继续。

## 1. 准备环境和 BF16 服务

实测环境为一张 NVIDIA L40S、约 32 GiB 主机内存和 TensorRT-LLM 1.2.0。宿主机需要 Python 3.10+、curl、可通过 sudo 运行的 `/usr/bin/docker`，以及已为 Docker 配置的 NVIDIA Container Toolkit。先验证容器能看到 GPU。

```bash
image=nvcr.io/nvidia/tensorrt-llm/release:1.2.0
lab="$HOME/trtllm-lab"
mkdir -p "$lab/models"
sudo /usr/bin/docker run --rm --runtime=nvidia --gpus all "$image" nvidia-smi
```

将完整 BF16 模型目录放在 `$lab/models/Qwen2.5-1.5B-Instruct`。确认该目录直接包含 `config.json`、分词器文件和实际的 `.safetensors` 权重文件。已下载模型可从本地复制，服务配置为离线加载。[Qwen 官方模型](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)

首次搭建时创建下列容器。已有同配置 `trtllm-lab` 的机器直接复用，若容器已停止可用 `sudo /usr/bin/docker start trtllm-lab` 启动。保持容器名称、挂载路径、端口映射和 `bash -lc` 启动方式，后续脚本会读取这些设置。

```bash
sudo /usr/bin/docker run -d --name trtllm-lab \
  --runtime=nvidia --gpus all --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  --publish 127.0.0.1:8000:8000 --volume "$lab:/workspace" \
  "$image" bash -lc 'HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 trtllm-serve /workspace/models/Qwen2.5-1.5B-Instruct --backend pytorch --host 0.0.0.0 --port 8000 --max_batch_size 4 --max_seq_len 2048 --max_num_tokens 2048 --kv_cache_free_gpu_memory_fraction 0.5'
```

等待模型加载并查看模型 ID。正常情况下列表包含 `Qwen2.5-1.5B-Instruct`。若等待超时，使用 `sudo /usr/bin/docker logs --tail 80 trtllm-lab` 查看原因。

```bash
PYTHONPATH=scripts python3 -c 'from run_batch_trial import BASE, wait_ready; wait_ready(BASE)'
curl -fsS http://127.0.0.1:8000/v1/models
```

## 2. 服务端批大小与客户端并发

“并发 32”表示客户端同时发出 32 个请求。“批大小上限 4”限制服务在一个批次中能处理的序列数。固定前者改变后者，就能观察批处理能力如何影响首个输出的等待时间。

```bash
batch4_dir=$(mktemp -d "$lab/stream-b4-XXXXXX")
python3 scripts/stream_batch_probe.py "$batch4_dir"
python3 scripts/run_batch_trial.py 8
python3 scripts/run_batch_trial.py 16
```

每种服务配置都测并发 1、2、4、8、16、32，各做三轮。首次预热后，每轮轮换并发档位的测试顺序。每个目录的 `workload.json` 记录请求设置，`trials.jsonl` 记录逐请求测量值，`summary.txt` 汇总各轮统计量的中位数。TPOT 表示首个输出之后平均每生成一个 token 的用时，TTFT 表示客户端收到第一段非空文本的用时。先看吞吐从哪档并发开始趋平，再看同一档的 TTFT P95 是否继续上升。

## 3. KV Cache 容量与上下文长度

KV Cache 保存生成过程中后续 token 会复用的中间结果。先在预留比例 0.5 下记录启动时分配的缓存块数和容量，再固定客户端并发为 1，测试 128、512、1536 个输入 token，每个请求输出 128 个 token。

```bash
kv_dir=$(mktemp -d "$lab/kv-baseline-XXXXXX")
started=$(sudo /usr/bin/docker inspect -f '{{.State.StartedAt}}' trtllm-lab)
sudo /usr/bin/docker logs --since "$started" trtllm-lab 2>&1 \
  | grep -Ei 'Estimated max memory in KV cache|Max KV cache blocks per sequence|Number of tokens per block|for max tokens in paged KV cache' \
  | tee "$kv_dir/kv-startup.txt"
python3 scripts/kv_length_probe.py "$kv_dir"
python3 scripts/run_batch_trial.py --kv-fraction 0.25 --baseline-run "$kv_dir"/length-*
```

最后一条命令使用本次基线唯一的 `length-*` 目录，重放同一组输入。用两份 `kv-startup.txt` 中最终缓存池的分配记录比较容量，再用两份 `length-*/summary.txt` 比较延迟。低并发请求能同时容纳在两种缓存池中时，减少预留容量也可能只带来很小的延迟变化。

再将序列上限由 2048 调到 1024，观察同一输入在两种配置下的 HTTP 状态、实际输出长度和结束原因。

```bash
python3 scripts/run_batch_trial.py --max-seq-len 1024
```

可重点核对 `seq-comparison-*/seq-*.jsonl` 中的两条请求。当输入占了 960 个 token，要求再生成 128 个时，1024 的上限还剩多少输出空间？当输入本身已有 1536 个 token，服务器如何回应？

## 4. BF16 与 FP8 量化

先用原模型回答六个固定问题。再针对同一个模型校准和导出 FP8 权重，在相同服务参数下比较答案、权重文件大小和速度。

```bash
quant_dir=$(mktemp -d "$lab/quant-base-XXXXXX")
set -o pipefail
sudo /usr/bin/docker exec -i -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  trtllm-lab python3 -u - < scripts/quant_reference.py | tee "$quant_dir/reference.txt"
python3 scripts/fp8_export_job.py
```

首次导出会下载 `transformers-4.56.2-py3-none-any.whl`。如果服务器离线，可事先将该文件放到 `$lab/`。脚本验证文件的 SHA-256，在独立容器内安装依赖，然后使用 24 段本地对话校准。导出日志中核对 `quant_algo`、`kv_cache_quant_algo`、FP8 张量数量和权重大小。本配方保留 KV Cache 原有精度。

复制终端中 `Verified FP8 checkpoint:` 后面的完整目录，在下面第一条命令提示时粘贴并按回车。

```bash
read -r -p 'FP8 模型的完整目录：' checkpoint
python3 scripts/fp8_quality_trial.py --checkpoint "$checkpoint" --reference "$quant_dir/reference.txt"
python3 scripts/fp8_quality_trial.py --checkpoint "$checkpoint" --benchmark
```

质量对照会在 `quant-quality-*/answers.jsonl` 中保留逐题结果。六题用于检查具体任务上的行为变化，计分相同时也要查看哪些答案改变。性能对照现场重测 BF16 与 FP8，固定输出 128 个 token，核对两种精度的实际输入长度和缓存命中分布。`quant-perf-*/comparison.txt` 汇总吞吐、TTFT、TPOT 与端到端延迟。

## 5. 为什么某些请求等很久才有第一段输出

在原始 BF16、批大小上限 4 的配置下开启引擎请求计时，分别发送 4 个和 32 个同时到达的请求。脚本为计时服务分配临时的本机端口，会自动发送预热请求、执行三轮正式测量，并恢复原服务。

```bash
python3 scripts/queue_timing_trial.py
```

从 `queue-timing-*/summary.txt` 里选取脚本标出的同一条真实请求。引擎收到请求至第一次调度，以及第一次调度至引擎生成首个 token，这两段可以相加得到这条请求的引擎首 token 延迟。第一段包含首次调度前的各项工作。表中各列的 P95 可能来自不同请求，对单条请求分解应以表下方的匹配记录为准。`round-*-c*.json` 保留这轮的原始记录，`server.log` 保留服务日志。

## 6. 实验结束

各切换脚本正常结束后会恢复 BF16 基线。可用 `curl -fsS http://127.0.0.1:8000/v1/models` 确认。需要释放显存时运行 `sudo /usr/bin/docker stop trtllm-lab`。下次用 `sudo /usr/bin/docker start trtllm-lab` 启动，等待模型就绪即可继续。实验数据保存在宿主机的 `$HOME/trtllm-lab/`。
