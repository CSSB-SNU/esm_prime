"""Predict one monomer with ESMPrime or Default ESMFold and optionally score against native.

Run in a stock fair-esm ESMFold v1 environment with CUDA. USalign is required only for scoring.
    python esmprime.py target.fasta prime.pdb --adapter prime.pt --native native.pdb --paper ef-low640
    python esmprime.py target.fasta default.pdb --native native.pdb --paper ef-low640

Use --paper cameo for that benchmark. Omit --paper for an ordinary FASTA sequence.
The base encoder and folding trunk are loaded by fair-esm through the standard Torch cache.
"""
import argparse
import os
import re
import subprocess
from pathlib import Path

import esm
import torch


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fasta", type=Path, help="Single-record protein FASTA")
    parser.add_argument("output", type=Path, help="Output PDB path")
    parser.add_argument("--adapter", type=Path, help="Prime adapter; omit for Default")
    parser.add_argument("--native", type=Path, help="Native single-chain structure for TM-score")
    parser.add_argument("--usalign", default=os.environ.get("USALIGN", "USalign"))
    parser.add_argument("--paper", choices=["ef-low640", "cameo"],
                        help="Reproduce the published sequence handling and precision")
    args = parser.parse_args()
    lines = args.fasta.read_text().strip().splitlines()
    if not lines or not lines[0].startswith(">"):
        parser.error("Supply one FASTA record")
    sequence = "".join(line.strip() for line in lines[1:]).upper()
    if not re.fullmatch("[A-Z]+", sequence):
        parser.error("Expected one nonempty, single-chain amino acid sequence")
    return args, sequence


def tm_scores(executable, prediction, native):
    output = subprocess.check_output([str(executable), str(prediction), str(native),
                                      "-mol", "prot"], universal_newlines=True)
    scores = re.findall(r"^TM-score=\s*([0-9.]+)", output, re.MULTILINE)
    if len(scores) != 2:
        raise ValueError("Expected prediction- and native-normalized scores from USalign")
    return tuple(map(float, scores))


@torch.no_grad()
def load_model(adapter=None, fp32=False):
    model = esm.pretrained.esmfold_v1()
    if adapter is not None or fp32:
        # Start from the original ESM-2 tensors before ESMFold's default FP16 cast.
        model.esm, _ = esm.pretrained.esm2_t36_3B_UR50D()
    if adapter is not None:
        checkpoint = torch.load(str(adapter), map_location="cpu")
        state = checkpoint.get("model_state_dict", checkpoint)
        layers = {name[:-7] for name in state if name.endswith(".lora_A")}
        expected = {name + suffix for name in layers for suffix in (".lora_A", ".lora_B", ".bias")}
        if len(layers) != 216 or set(state) != expected:
            raise ValueError("Expected the ESMPrime rank-16 adapter and its 216 trained biases")
        for name in sorted(layers):
            layer = model.esm.get_submodule(name)
            a, b = state[name + ".lora_A"], state[name + ".lora_B"]
            layer.weight.add_((b.float() @ a.float()) / 16)
            layer.bias.copy_(state[name + ".bias"])
    return model.eval().cuda()


if __name__ == "__main__":
    args, sequence = arguments()
    model = load_model(args.adapter, fp32=args.paper == "cameo")
    # Both archived ESMFold v1 benchmark runners encoded a FASTA newline as X.
    if args.paper:
        sequence += "X"
    with torch.no_grad():
        args.output.write_text(model.infer_pdb(sequence))
    if args.native:
        print("TM-score %.5f" % max(tm_scores(args.usalign, args.output, args.native)))
