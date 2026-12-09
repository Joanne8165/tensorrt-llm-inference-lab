"""Inspect an on-disk checkpoint and run fixed answer checks against its local service."""

import argparse
import inspect
import json
import unicodedata
from collections import Counter
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from urllib.request import Request, urlopen


MODEL = "Qwen2.5-1.5B-Instruct"
CASES = (
    ("arithmetic", "计算 17 加 26。只输出一个阿拉伯数字结果。", "43"),
    ("extract", "从文本中提取订单号，只输出订单号。文本：客户已确认订单 KT-3097，周三发货。", "KT-3097"),
    ("classify", "把这条反馈归入「配送」或「质量」。只输出类别名称。反馈：包装完好，但送到时比约定晚了两天。", "配送"),
    ("lookup", "甲组有8人，乙组有12人，丙组有9人。人数最多的是哪一组？只输出组名，如「甲组」。", "乙组"),
    ("order", "把 8、3、12、1 按从小到大排序。用英文逗号分隔，只输出这四个数。", "1,3,8,12"),
    ("logic", "只有周二和周四开会。今天是周三。今天开会吗？只输出「是」或「否」。", "否"),
)


def checkpoint_info(path):
    config = json.loads((path / "config.json").read_text())
    index = path / "model.safetensors.index.json"
    if index.is_file():
        files = [path / name for name in sorted(set(json.loads(index.read_text())["weight_map"].values()))]
    else:
        files = [path / "model.safetensors"]
    sizes = Counter()
    for file in files:
        with file.open("rb") as stream:
            header_size = int.from_bytes(stream.read(8), "little")
            header = json.loads(stream.read(header_size))
        for name, tensor in header.items():
            if name != "__metadata__":
                start, end = tensor["data_offsets"]
                sizes[tensor["dtype"]] += end - start
    return {"model_type": config.get("model_type"), "config_dtype": config.get("torch_dtype") or config.get("dtype"),
            "tensor_bytes_by_dtype": dict(sizes), "weight_files": len(files),
            "weight_files_gib": round(sum(f.stat().st_size for f in files) / 1024**3, 4)}


def tools_info():
    packages = {}
    for name in ("tensorrt-llm", "torch", "transformers", "nvidia-modelopt", "safetensors"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    try:
        import modelopt.torch.quantization as mtq
        from modelopt.torch.export import export_hf_checkpoint
        packages["fp8_recipe_available"] = hasattr(mtq, "FP8_DEFAULT_CFG")
        packages["quantize_signature"] = str(inspect.signature(mtq.quantize))
        packages["export_signature"] = str(inspect.signature(export_hf_checkpoint))
    except Exception as exc:
        packages["modelopt_import_error"] = f"{type(exc).__name__}: {exc}"
    return packages


def normalized(text):
    return "".join(unicodedata.normalize("NFKC", text).split())


def answer_rows(model):
    url = "http://127.0.0.1:8000/v1"
    with urlopen(url + "/models", timeout=10) as response:
        available = [item["id"] for item in json.load(response)["data"]]
    if model not in available:
        raise ValueError(f"Expected {model}. Available models: {available}")
    for name, prompt, expected in CASES:
        payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
                   "temperature": 0, "max_tokens": 48, "stream": False}
        request = Request(url + "/chat/completions", data=json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=90) as response:
            data = json.load(response)
        if data.get("model") != model:
            raise ValueError(f"Expected a response from {model}, got {data.get('model')}")
        choice = data["choices"][0]
        answer = choice["message"]["content"]
        correct = normalized(answer) == normalized(expected)
        yield {"case": name, "prompt": prompt, "expected": expected, "answer": answer,
               "match": correct, "finish": choice["finish_reason"]}


def evaluate(model):
    matched = 0
    for row in answer_rows(model):
        matched += int(row["match"])
        print(json.dumps(row, ensure_ascii=False), flush=True)
    print(f"Answer format and value matched: {matched}/{len(CASES)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("/workspace/models") / MODEL)
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args()
    print("Checkpoint:", json.dumps(checkpoint_info(args.checkpoint)), flush=True)
    print("Container:", json.dumps(tools_info()), flush=True)
    evaluate(args.model)
