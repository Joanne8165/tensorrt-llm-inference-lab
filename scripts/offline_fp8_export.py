"""Calibrate a local Qwen2.5 checkpoint and export ModelOpt per-tensor FP8."""

import argparse
import json
import math
import os
import tempfile
from importlib.metadata import version
from pathlib import Path


# Small fixed calibration corpus for this deployment experiment. Teacher-forced
# assistant replies expose both question and response tokens during calibration.
CALIBRATION = (
    ("如何判断一个进程是否正在监听端口？", "可以运行 ss -ltnp，找到目标端口后核对对应的进程名称和 PID。"),
    ("用一句话解释什么是推理延迟。", "推理延迟是从提交请求到收到结果所经历的时间。"),
    ("把下面一句话改写得更礼貌：赶快把会议纪要发给我。", "方便的时候，请把会议纪要发给我，谢谢。"),
    ("下班前要备份代码、给植物浇水、关闭显示器。请整理成待办清单。", "1. 备份代码。\n2. 给植物浇水。\n3. 关闭显示器。"),
    ("Translate into Chinese: The coastal path closes at sunset.", "海边小径在日落时关闭。"),
    ("有一组每分钟温度数据，如果缺了一个样本，应该怎么标记？", "先将该时间点标记为缺失，保留原始时间戳。插值时另存处理后的数据。"),
    ("阅读记录：夜里下雨，上午转晴。用四个字概括天气变化。", "雨过天晴。"),
    ("仓库原有56箱，周一发走9箱，周二收到7箱，还剩多少？请写出算式。", "56 - 9 + 7 = 54，因此还剩54箱。"),
    ("水结冰时通常会发生什么体积变化？", "在常压下水结成冰时体积会增大。"),
    ("Explain why padding a batch wastes work.", "If all sequences are padded to the longest one, some operations may still process those extra positions."),
    ("Write a Python function that returns the square of a number.", "def square(x):\n    return x * x"),
    ("请用英文写一条提醒：图书馆周五下午提前关闭。", "Reminder: the library closes early on Friday afternoon."),
    ("请解释缓存与持久化存储的区别。", "缓存主要用来加快访问，内容可以按需淘汰。持久化存储负责长期保存数据。"),
    ("List two reasons a network request might time out.", "The server may be overloaded, or the connection may be too slow to deliver the response in time."),
    ("把城市与气温写成JSON：杭州18摄氏度。", '{"city":"杭州","temperature_c":18}'),
    ("阅读下面两句：雨停后小林带伞出门，因为天气预报说下午还有阵雨。小林为什么带伞？", "天气预报提示下午可能还有阵雨，他带伞是为了应对天气变化。"),
    ("为什么做性能实验要有预热阶段？", "初次请求可能触发初始化、内存分配或内核编译。先预热可以单独观察之后的运行表现。"),
    ("Convert forty-five minutes into seconds.", "One minute has sixty seconds, so forty-five minutes is 2700 seconds."),
    ("给新同事解释中位数和平均数的区别，并说说它们什么时候差别大。", "平均数把每个数值都计入总和，中位数取排序后的中间位置。少量极端值常使平均数偏离大多数样本。"),
    ("Rewrite this error for a beginner: The requested directory cannot be found.", "The program could not find that folder. Check the spelling and the folder's location."),
    ("A worker reads items from a queue. Explain what happens if arrivals exceed its processing rate for several minutes.", "The backlog grows while arrivals exceed departures. New items spend longer waiting, even if each item takes the same amount of time to process."),
    ("服务日志显示下午两点后响应变慢。列出排查的前三步，并说明每一步要看什么。", "先确认延迟增长的时间段和请求类型，再对照调用量与错误率，最后检查同一时间段的资源使用和部署记录。对比正常样本能帮助缩小范围。"),
    ("把一段散文改成通知时，应优先保留哪些信息？", "保留时间、地点、对象和需要执行的动作，让读者能够直接判断自己何时做什么。"),
    ("写一句话区分磁盘上模型文件的大小和 GPU 上运行服务时的显存占用。", "模型文件记录参数，服务运行时还需为中间计算、缓存以及框架分配额外显存。"),
)


def verify_checkpoint(path, source_tokenizer):
    from safetensors import safe_open
    from transformers import AutoTokenizer

    config = json.loads((path / "config.json").read_text())
    quant = json.loads((path / "hf_quant_config.json").read_text())["quantization"]
    if config["model_type"] != "qwen2" or quant["quant_algo"] != "FP8" or quant.get("kv_cache_quant_algo") is not None:
        raise ValueError(f"Unexpected model or quantization metadata: {config['model_type']}, {quant}")

    sample = [{"role": "user", "content": CALIBRATION[0][0]}]
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if tokenizer.apply_chat_template(sample, add_generation_prompt=True) != source_tokenizer.apply_chat_template(sample, add_generation_prompt=True):
        raise ValueError("The exported tokenizer changed a sample chat encoding")

    index = path / "model.safetensors.index.json"
    if index.is_file():
        parts = [path / name for name in sorted(set(json.loads(index.read_text())["weight_map"].values()))]
    else:
        parts = [path / "model.safetensors"]
    dtypes = {}
    scales = {}
    for part in parts:
        with safe_open(part, framework="pt", device="cpu") as tensors:
            for name in tensors.keys():
                dtypes[name] = tensors.get_slice(name).get_dtype()
                if name.endswith((".input_scale", ".weight_scale")):
                    scales[name] = tensors.get_tensor(name).item()
    expected_layers = int(config["num_hidden_layers"])
    fp8_weights = [key for key, dtype in dtypes.items() if dtype.startswith("F8_E4M3") and key.endswith(".weight")]
    projections = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                   "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
    for i in range(expected_layers):
        for name in projections:
            module = f"model.layers.{i}.{name}"
            if not dtypes.get(f"{module}.weight", "").startswith("F8_E4M3"):
                raise ValueError(f"Missing E4M3 weight: {module}")
            for suffix in (".weight_scale", ".input_scale"):
                value = scales.get(module + suffix, 0)
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(f"Missing or invalid {module}{suffix}")
    return {"quant_algo": quant["quant_algo"], "kv_cache_quant_algo": quant.get("kv_cache_quant_algo"),
            "fp8_weight_tensors": len(fp8_weights), "scale_tensors": len(scales),
            "weight_files_gib": round(sum(p.stat().st_size for p in parts) / 1024**3, 4)}


def export(source, output):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    import modelopt.torch.quantization as mtq
    from modelopt.torch.export import export_hf_checkpoint
    from transformers import AutoModelForCausalLM, AutoTokenizer

    source = source.resolve(strict=True)
    output = output.resolve()
    if output.is_relative_to(source) or output.exists():
        raise ValueError(f"Choose a fresh output directory outside the source model: {output}")
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA device available in quantization container")
    print("Export environment:", json.dumps({"gpu": torch.cuda.get_device_name(0), "source": str(source),
          "modelopt": version("nvidia-modelopt"), "transformers": version("transformers"),
          "torch": torch.__version__, "calibration_chats": len(CALIBRATION)}), flush=True)
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(source, local_files_only=True, torch_dtype=torch.bfloat16,
                                                 device_map={"": 0}, attn_implementation="sdpa").eval()
    if model.config.model_type != "qwen2":
        raise ValueError(f"Expected Qwen2 architecture, found {model.config.model_type}")

    @torch.inference_mode()
    def calibrate(module):
        tokens_seen = 0
        for question, answer in CALIBRATION:
            chat = [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
            ids = tokenizer.apply_chat_template(chat, tokenize=True, return_tensors="pt", return_dict=False).to("cuda:0")
            module(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
            tokens_seen += ids.numel()
        print(f"Calibrated on {len(CALIBRATION)} local conversations / {tokens_seen} tokens", flush=True)

    model = mtq.quantize(model, mtq.FP8_DEFAULT_CFG, forward_loop=calibrate)
    with tempfile.TemporaryDirectory(prefix=".fp8-stage-", dir=output.parent) as tmp:
        checkpoint = Path(tmp) / "checkpoint"
        export_hf_checkpoint(model, dtype=torch.bfloat16, export_dir=checkpoint)
        tokenizer.save_pretrained(checkpoint)
        report = verify_checkpoint(checkpoint, tokenizer)
        checkpoint.rename(output)
    print("FP8 checkpoint verified:", json.dumps(report), flush=True)
    print(f"FP8 export complete: {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.source, args.output)
