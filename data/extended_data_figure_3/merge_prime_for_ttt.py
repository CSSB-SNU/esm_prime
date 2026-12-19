#!/usr/bin/env python3
"""Merge ESMPrime rank-16 LoRA weights into ESM-2 3B for ProteinTTT initialization (Ext. Data Fig. 3).

Formula (in FP32, then cast to FP16 to match stock ESMFold/ProteinTTT):
  W_prime = W_base + (lora_B @ lora_A) / 16
  bias_prime = saved_bias
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-weights", type=Path, required=True, help="Path to esm2_t36_3B_UR50D.pt.")
    parser.add_argument("--contact-weights", type=Path, required=True, help="Path to esm2_t36_3B_UR50D-contact-regression.pt.")
    parser.add_argument("--adapter", type=Path, required=True, help="Path to esmprime.pt.")
    parser.add_argument("--output", type=Path, required=True, help="Output merged FP16 ESM-2 checkpoint path.")
    args = parser.parse_args()

    import esm
    import torch

    base_data = torch.load(args.base_weights, map_location="cpu", weights_only=False)
    cfg = base_data["cfg"]
    contact_data = torch.load(args.contact_weights, map_location="cpu", weights_only=False)
    encoder, _alphabet = esm.pretrained.load_model_and_alphabet_core(
        "esm2_t36_3B_UR50D", base_data, contact_data
    )

    ckpt = torch.load(args.adapter, map_location="cpu", weights_only=False)
    adapters = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    modules = sorted(k[:-7] for k in adapters if k.endswith(".lora_A"))
    if len(modules) != 216:
        raise ValueError(f"Expected 216 rank-16 LoRA modules; found {len(modules)}")

    with torch.no_grad():
        for name in modules:
            layer = encoder.get_submodule(name)
            a = adapters[name + ".lora_A"].float()
            b = adapters[name + ".lora_B"].float()
            bias = adapters[name + ".bias"].float()
            rank = a.shape[0]
            layer.weight.add_((b @ a) * (1.0 / rank))
            layer.bias.copy_(bias)

    encoder.half().eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": cfg, "model": encoder.state_dict()}, args.output)
    print(f"Merged {len(modules)} LoRA modules (FP32 -> FP16) into {args.output}")


if __name__ == "__main__":
    main()
