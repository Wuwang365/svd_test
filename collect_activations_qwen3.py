#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_PROMPTS = [
    "请用三句话介绍一下低秩分解在大模型压缩中的作用。",
    "下面这段文本请做摘要：今天我们讨论了模型蒸馏、剪枝和量化。",
    "给出一个 Python 函数，判断一个字符串是否为回文。",
    "解释一下为什么 RMSNorm 在大模型中常见。",
    "请把这句话翻译成英文：机器学习正在改变软件工程。",
    "列出三个提高推理速度的工程技巧。",
    "写一段简短对话，主题是团队代码评审。",
    "请将 1024、2048、4096 的关系用一句话描述。",
    "什么是 attention 的 q、k、v，它们分别做什么？",
    "请给出一个学习线性代数的 7 天计划。",
]

CALIBRATION_TOPICS = [
    "低秩分解",
    "模型量化",
    "注意力机制",
    "RMSNorm",
    "KV cache",
    "Python 调试",
    "代码评审",
    "数据库索引",
    "操作系统调度",
    "网络协议",
    "线性代数",
    "概率统计",
    "机器翻译",
    "文本摘要",
    "数学证明",
    "软件测试",
    "边缘设备推理",
    "GPU 内存优化",
    "分布式训练",
    "日志分析",
    "安全审计",
    "产品需求",
    "实验设计",
    "技术写作",
    "中文分词",
    "向量检索",
    "缓存策略",
    "异常处理",
    "性能瓶颈",
    "数据清洗",
    "提示词工程",
    "模型评估",
]

CALIBRATION_TEMPLATES = [
    "请用三句话解释{topic}，并给出一个具体例子。",
    "围绕{topic}写一段简短的技术说明，要求逻辑清晰。",
    "请列出{topic}中最常见的三个问题，并说明解决思路。",
    "把{topic}讲给刚入门的工程师听，避免使用过多术语。",
    "请比较{topic}在训练阶段和推理阶段的差异。",
    "给出一个和{topic}相关的 Python 小例子。",
    "请把下面主题整理成项目备忘录：{topic}。",
    "设计一个验证{topic}效果的实验，并说明观察指标。",
    "请从系统工程角度分析{topic}的优缺点。",
    "写一段关于{topic}的问答，包含一个追问和回答。",
    "请将{topic}相关内容翻译成英文，并保留关键技术名词。",
    "给出{topic}的排查清单，按优先级排序。",
    "请为{topic}写一个单元测试或评估方案。",
    "解释{topic}和模型压缩之间可能存在的联系。",
    "请生成一段包含{topic}的长文本摘要任务输入。",
    "围绕{topic}写一个边界情况分析。",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Collect calibration activations for Qwen3 GGUF decomposition.")
    p.add_argument(
        "--hf-model-dir",
        default="/home/jetson/model_weights/qwen3-0.6b",
        help="HF model directory for activation collection",
    )
    p.add_argument("--out", default="./outputs/activations_qwen3_0.6b.npz", help="Output activation npz path")
    p.add_argument("--prompt-file", default=None, help="Optional JSON file containing a string list of prompts")
    p.add_argument(
        "--num-calibration-samples",
        type=int,
        default=512,
        help="Number of calibration prompts to run after prompt expansion/truncation",
    )
    p.add_argument("--max-length", type=int, default=256, help="Tokenization max length")
    p.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"], help="Model dtype")
    p.add_argument("--device", default="auto", help="cuda/cpu/auto")
    p.add_argument("--use-fast-tokenizer", action="store_true", help="Use fast tokenizer backend")
    return p.parse_args()


def hf_to_gguf_weight_name(hf_name: str) -> Optional[str]:
    if not hf_name.startswith("model.layers.") or not hf_name.endswith(".weight"):
        return None
    parts = hf_name.split(".")
    if len(parts) != 6:
        return None
    _, _, layer_idx, block, sub, weight = parts
    if weight != "weight":
        return None
    if block == "self_attn":
        mapping = {
            "q_proj": "attn_q",
            "k_proj": "attn_k",
            "v_proj": "attn_v",
            "o_proj": "attn_output",
        }
        gguf_sub = mapping.get(sub)
        if gguf_sub is None:
            return None
        return f"blk.{layer_idx}.{gguf_sub}.weight"
    if block == "mlp":
        mapping = {
            "gate_proj": "ffn_gate",
            "up_proj": "ffn_up",
            "down_proj": "ffn_down",
        }
        gguf_sub = mapping.get(sub)
        if gguf_sub is None:
            return None
        return f"blk.{layer_idx}.{gguf_sub}.weight"
    return None


def load_prompts(path: Optional[str]) -> List[str]:
    if not path:
        return DEFAULT_PROMPTS
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data or not all(isinstance(x, str) for x in data):
        raise ValueError("prompt-file must be a non-empty JSON string list")
    return data


def expand_prompts(prompts: List[str], target_count: int) -> List[str]:
    if target_count <= 0:
        raise ValueError("num-calibration-samples must be positive")
    if len(prompts) >= target_count:
        return prompts[:target_count]

    expanded = list(prompts)
    idx = 0
    while len(expanded) < target_count:
        topic = CALIBRATION_TOPICS[idx % len(CALIBRATION_TOPICS)]
        template = CALIBRATION_TEMPLATES[(idx // len(CALIBRATION_TOPICS)) % len(CALIBRATION_TEMPLATES)]
        expanded.append(template.format(topic=topic))
        idx += 1
    return expanded


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def resolve_dtype(dtype: str) -> torch.dtype:
    if dtype == "float16":
        return torch.float16
    if dtype == "bfloat16":
        return torch.bfloat16
    return torch.float32


def main() -> None:
    args = parse_args()
    prompts = expand_prompts(load_prompts(args.prompt_file), args.num_calibration_samples)
    device = resolve_device(args.device)
    torch_dtype = resolve_dtype(args.dtype)

    tokenizer = AutoTokenizer.from_pretrained(
        args.hf_model_dir,
        trust_remote_code=True,
        use_fast=args.use_fast_tokenizer,
    )
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.hf_model_dir,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
        device_map=None,
    ).to(device)
    model.eval()

    cache: Dict[str, List[np.ndarray]] = {}
    handles = []

    name_to_module = dict(model.named_modules())
    for hf_weight_name, _ in model.state_dict().items():
        gguf_name = hf_to_gguf_weight_name(hf_weight_name)
        if gguf_name is None:
            continue
        module_name = hf_weight_name[: -len(".weight")]
        module = name_to_module.get(module_name)
        if not isinstance(module, torch.nn.Linear):
            continue

        def make_hook(dst_name: str):
            def _hook(_module, inputs, _outputs):
                if not inputs:
                    return
                x = inputs[0].detach().float()
                if x.dim() == 2:
                    x = x.unsqueeze(1)
                x = x.reshape(-1, x.shape[-1]).T.contiguous().cpu().numpy()
                cache.setdefault(dst_name, []).append(x)

            return _hook

        handles.append(module.register_forward_hook(make_hook(gguf_name)))

    with torch.no_grad():
        for text in prompts:
            batch = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=args.max_length,
                padding=False,
            )
            batch = {k: v.to(device) for k, v in batch.items()}
            _ = model(**batch)

    for h in handles:
        h.remove()

    out: Dict[str, np.ndarray] = {}
    for k, chunks in cache.items():
        if not chunks:
            continue
        out[k] = np.concatenate(chunks, axis=1).astype(np.float32)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **out)

    print(f"Collected prompts: {len(prompts)}")
    print(f"Collected layers: {len(out)}")
    print(f"Saved activations: {out_path}")


if __name__ == "__main__":
    main()
