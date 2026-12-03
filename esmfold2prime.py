"""Predict one protein assembly with ESMFold2 Full and an ESMC Prime adapter.

    python esmfold2prime.py target.fasta prime.pdb --adapter prime.adapter.pt
    python esmfold2prime.py target.fasta prime.pdb --adapter prime.adapter.pt --native native.pdb
    python esmfold2prime.py chains.fasta complex.cif --adapter prime.adapter.pt --seed 23 --samples 5

Use one FASTA record per chain in assembly order. Repeat a record for each homomer copy.
Use the Biohub ESMFold2 CUDA environment with Transformer Engine and FlashAttention 2.
Keep esmc_lora.py alongside this file.
Scoring needs USalign on PATH (or set USALIGN) and a single-chain native structure.
With --native, the example also writes prime.seed1.pdb and prime.seed2.pdb and
prints the mean of the three native-length-normalized TM-scores.
"""
import argparse
import os
import re
import subprocess
from pathlib import Path
from statistics import mean

import torch
from Bio import SeqIO
from esm.models.esmfold2 import ESMFold2InputBuilder, ProteinInput, StructurePredictionInput
from esm.models.esmfold2.processor import _seed_context
from esm.utils.structure.protein_complex import SINGLE_LETTER_CHAIN_IDS
from esmc_lora import inject_esmc_lora, load_esmc_lora_state_dict
from transformers.models.esmc.modeling_esmc import ESMCModel
from transformers.models.esmfold2.modeling_esmfold2 import ESMFold2Model
from transformers.models.esmfold2.modeling_esmfold2_common import compute_lm_hidden_states


def load_model(adapter, multichain=False):
    state = torch.load(adapter, map_location="cpu", weights_only=True)["adapter_state_dict"]
    encoder = ESMCModel.from_pretrained(
        "biohub/ESMC-6B", revision="45b0fa5d7fb06faefbd5e3b89bdcef35d564e79a",
        dtype=torch.bfloat16, attn_implementation="sdpa" if multichain else "flash_attention_2",
    ).to(device="cuda", dtype=torch.bfloat16)
    # Keep the base in BF16 and load the adapter branches in FP32.
    inject_esmc_lora(encoder, rank=int(state["_esmc_lora.rank"]), alpha=float(state["_esmc_lora.alpha"]))
    load_esmc_lora_state_dict(encoder, state, strict=True)
    model = ESMFold2Model.from_pretrained(
        "biohub/ESMFold2", revision="8fc3ff471022fdce52c77030685eb775de0c00a3",
        load_esmc=False, dtype=torch.float32,
    ).cuda()
    model._esmc = encoder
    model.config.lm_encoder.lm_dropout = 0.0
    model.config.lm_encoder.per_loop_lm_dropout = False
    return model.eval()


def tm_score(prediction, native):
    output = subprocess.check_output(
        [os.environ.get("USALIGN", "USalign"), prediction, native, "-mol", "prot"], text=True
    )
    _, native_score = re.findall(r"^TM-score=\s*([0-9.]+)", output, re.MULTILINE)
    return float(native_score)


def fold_monomer(model, builder, target, seed, samples):
    features, chains = builder.prepare_input(target, seed=seed, device=model.device)
    if features["msa"].shape[1] != 1:
        raise ValueError("The manuscript monomer protocol requires a single-sequence MSA")

    # The manuscript evaluator separately seeds the adapted encoder and the folding model.
    device_type = features["input_ids"].device.type
    with _seed_context(seed), torch.autocast(device_type, dtype=torch.bfloat16, enabled=device_type == "cuda"):
        hidden = compute_lm_hidden_states(
            model._esmc, features["input_ids"], features["asym_id"], features["residue_index"],
            features["mol_type"], features["token_attention_mask"],
        )
    with _seed_context(seed):
        output = model(
            **features, lm_hidden_states=hidden, num_loops=20, num_sampling_steps=100,
            num_diffusion_samples=samples, msa_max_depth=1, msa_column_mask_rate=0.0,
            msa_subsample_at_inference=False,
        )
    return builder.decode(output, features, chains, num_diffusion_samples=samples)


@torch.inference_mode()
def predict(fasta, output, adapter, native=None, seed=0, samples=1):
    sequences = [str(record.seq).upper() for record in SeqIO.parse(fasta, "fasta")]
    if not 1 <= len(sequences) <= len(SINGLE_LETTER_CHAIN_IDS) or any(
        not re.fullmatch(r"[A-Z]+", seq) for seq in sequences
    ):
        raise ValueError("Supply 1–62 protein FASTA records with one nonempty sequence per chain")
    if native and (len(sequences) != 1 or seed != 0 or samples != 1):
        raise ValueError("--native uses the three-seed monomer TM-score protocol")
    if samples < 1 or output.suffix.lower() not in {".pdb", ".cif", ".mmcif"}:
        raise ValueError("Use a positive sample count and a .pdb, .cif, or .mmcif output")
    target = StructurePredictionInput(sequences=[
        ProteinInput(id=chain, sequence=seq) for chain, seq in zip(SINGLE_LETTER_CHAIN_IDS, sequences)
    ])
    model = load_model(adapter, multichain=len(sequences) > 1)
    builder = ESMFold2InputBuilder()
    scores = []
    for run_seed in (range(3) if native else [seed]):
        if len(sequences) == 1:
            results = fold_monomer(model, builder, target, run_seed, samples)
        else:
            results = builder.fold(
                model, target, seed=run_seed, num_loops=20, num_sampling_steps=100, num_diffusion_samples=samples,
                lm_mask_pct=0.0, lm_dropout=0.0, msa_max_depth=None, msa_column_mask_rate=0.0,
            )
        for index, result in enumerate([results] if samples == 1 else results):
            tag = f".seed{run_seed}" if native and run_seed else ""
            if index:
                tag += f".sample{index}"
            path = output.with_name(f"{output.stem}{tag}{output.suffix}")
            if path.suffix.lower() == ".pdb":
                result.complex.to_protein_complex().normalize_chain_ids_for_pdb().to_pdb(path)
            else:
                path.write_text(result.complex.to_mmcif())
            print(f"{path}  seed {run_seed}  sample {index}  pTM {float(result.ptm):.6f}")
            if native:
                scores.append(tm_score(path, native))
                print(f"Seed {run_seed} TM-score {scores[-1]:.5f}")
    if scores:
        print(f"Mean TM-score {mean(scores):.5f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fasta", type=Path)
    parser.add_argument("output", type=Path, help="Output PDB or mmCIF for the first sample")
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--native", type=Path, help="Also predict seeds 1 and 2 and report the paper TM-score")
    parser.add_argument("--seed", type=int, default=0, help="Feature preparation and diffusion seed")
    parser.add_argument("--samples", type=int, default=1, help="Diffusion samples in one forward pass")
    predict(**vars(parser.parse_args()))
