"""Build an A7 pack plan from the original safetensors header and config."""
import argparse
import json
import math
import struct
from pathlib import Path


def model_entries():
    yield "model.norm.weight", [896]
    for layer in range(24):
        prefix = f"model.layers.{layer}."
        yield prefix + "input_layernorm.weight", [896]
        yield prefix + "post_attention_layernorm.weight", [896]
        for name, width in (("q_proj", 896), ("k_proj", 128), ("v_proj", 128)):
            yield prefix + f"self_attn.{name}.bias", [width]
    for layer in range(24):
        prefix = f"model.layers.{layer}."
        for name, rows in (("q_proj", 896), ("k_proj", 128), ("v_proj", 128), ("o_proj", 896)):
            yield prefix + f"self_attn.{name}.weight", [rows, 896]
        for name, shape in (("gate_proj", [4864, 896]), ("up_proj", [4864, 896]), ("down_proj", [896, 4864])):
            yield prefix + f"mlp.{name}.weight", shape
    yield "model.embed_tokens.weight", [151936, 896]


def make_plan(source, config_path, output):
    config = json.loads(config_path.read_text())
    expected = {
        "model_type": "qwen2", "hidden_size": 896, "intermediate_size": 4864,
        "num_hidden_layers": 24, "num_attention_heads": 14, "num_key_value_heads": 2,
        "vocab_size": 151936, "hidden_act": "silu", "tie_word_embeddings": True,
        "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "use_sliding_window": False,
        "max_position_embeddings": 32768,
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"Unsupported config {key}={config.get(key)!r}, expected {value!r}")

    with source.open("rb") as file:
        prefix = file.read(8)
        size, = struct.unpack("<Q", prefix)
        if not 2 <= size <= 1 << 20:
            raise ValueError("Invalid safetensors header length")
        raw = prefix + file.read(size)
    if len(raw) != size + 8:
        raise ValueError("Truncated safetensors header")
    tensors = json.loads(raw[8:])
    tensors.pop("__metadata__", None)
    entries = list(model_entries())
    if set(tensors) != {name for name, _ in entries}:
        raise ValueError("Safetensors tensor names do not match Qwen2.5-0.5B")

    digest = 14695981039346656037
    for byte in raw:
        digest = ((digest ^ byte) * 1099511628211) & ((1 << 64) - 1)

    ranges = []
    plan = []
    for name, shape in entries:
        tensor = tensors[name]
        first, last = tensor["data_offsets"]
        if (tensor["dtype"] != "BF16" or tensor["shape"] != shape
                or first < 0 or last - first != 2 * math.prod(shape)):
            raise ValueError(f"Unsupported or malformed tensor {name}")
        ranges.append((first, last))
        plan.append(f"{len(raw) + first} {last - first}")
    end = 0
    for first, last in sorted(ranges):
        if first != end:
            raise ValueError("Safetensors data offsets are not contiguous")
        end = last
    source_size = source.stat().st_size
    if source_size not in (len(raw), len(raw) + end):
        raise ValueError("Source size disagrees with the safetensors header")
    output.write_text(f"A7PLAN1 {len(raw) + end} {len(raw)} {digest}\n" + "\n".join(plan) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original safetensors file or captured header")
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    make_plan(args.source, args.config, args.output)
