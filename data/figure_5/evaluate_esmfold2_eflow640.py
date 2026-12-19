#!/usr/bin/env python3
"""Generate Figure 5b-c ESMFold2-Prime EF-Low640 3-seed TM-scores and 3-way rescue Venn counts.

Protocol:
  - Load Biohub ESMC-6B (BF16, FlashAttention 2) and ESMFold2 (FP32) pinned to the
    manuscript revisions, once for `stock_split` (Default ESMFold2, no adapter) and
    once for `tuned_split` (ESMFold2-Prime with rank-16 ESMC LoRA adapter).
  - For each EF-Low640 monomer, predict 3 seeds (0, 1, 2) using the single-sequence
    protocol (`num_loops=20`, `num_sampling_steps=100`, `msa_max_depth=1`,
    `lm_dropout=0.0`) and average the 3 native-length-normalized USalign TM-scores.
  - Compute rescue flags relative to original Default ESMFold (`TM > 0.5` and
    `delta_TM > 0.1`) for ESMPrime, Default ESMFold2, and ESMFold2-Prime, and
    tabulate the 8 Venn regions.

Outputs:
  - bc_per_target_tm_scores_and_rescues.tsv
  - b_venn_regions.tsv
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import gc
import json
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys

ESMC_REV = "45b0fa5d7fb06faefbd5e3b89bdcef35d564e79a"
ESMFOLD2_REV = "8fc3ff471022fdce52c77030685eb775de0c00a3"


def read_tsv(path: Path) -> list[dict]:
    delim = "," if path.suffix == ".csv" else "\t"
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter=delim))


def write_tsv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_fasta(path: Path) -> list[tuple[str, str]]:
    records: list[tuple[str, str]] = []
    name: str | None = None
    chunks: list[str] = []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            if name is not None:
                records.append((name, "".join(chunks)))
            name = line[1:].split()[0]
            chunks = []
        else:
            chunks.append(line)
    if name is not None:
        records.append((name, "".join(chunks)))
    return records


def usalign_native_tm(prediction: Path, native: Path, usalign_bin: str) -> float:
    """Native-length-normalized TM-score (second TM-score line from USalign)."""
    output = subprocess.check_output(
        [usalign_bin, str(prediction), str(native), "-mol", "prot"],
        text=True,
    )
    scores = re.findall(r"^TM-score=\s*([0-9.]+)", output, re.MULTILINE)
    if len(scores) < 2:
        raise RuntimeError(f"Expected >=2 TM-scores from USalign for {prediction}")
    return float(scores[1])


def load_esmfold2_model(adapter_path: Path | None, esmc_lora_dir: Path, multichain: bool = False):
    import torch
    from transformers.models.esmc.modeling_esmc import ESMCModel
    from transformers.models.esmfold2.modeling_esmfold2 import ESMFold2Model

    encoder = ESMCModel.from_pretrained(
        "biohub/ESMC-6B",
        revision=ESMC_REV,
        dtype=torch.bfloat16,
        attn_implementation="sdpa" if multichain else "flash_attention_2",
    ).to(device="cuda", dtype=torch.bfloat16)

    if adapter_path is not None:
        if str(esmc_lora_dir) not in sys.path:
            sys.path.insert(0, str(esmc_lora_dir))
        from esmc_lora import inject_esmc_lora, load_esmc_lora_state_dict

        payload = torch.load(adapter_path, map_location="cpu", weights_only=False)
        state = payload.get("adapter_state_dict", payload.get("model_state_dict", payload))
        rank = int(state.get("_esmc_lora.rank", 16))
        alpha = float(state.get("_esmc_lora.alpha", 1.0))
        inject_esmc_lora(encoder, rank=rank, alpha=alpha)
        load_esmc_lora_state_dict(encoder, state, strict=True)

    model = ESMFold2Model.from_pretrained(
        "biohub/ESMFold2",
        revision=ESMFOLD2_REV,
        load_esmc=False,
        dtype=torch.float32,
    ).cuda()
    model._esmc = encoder
    model.config.lm_encoder.lm_dropout = 0.0
    model.config.lm_encoder.per_loop_lm_dropout = False
    return model.eval()


def fold_monomer_once(model, builder, seq: str, seed: int):
    import torch
    from esm.models.esmfold2 import ProteinInput, StructurePredictionInput
    from esm.models.esmfold2.processor import _seed_context
    from transformers.models.esmfold2.modeling_esmfold2_common import compute_lm_hidden_states

    target = StructurePredictionInput(sequences=[ProteinInput(id="A", sequence=seq)])
    features, chains = builder.prepare_input(target, seed=seed, device=model.device)
    device_type = features["input_ids"].device.type
    with torch.inference_mode():
        with _seed_context(seed), torch.autocast(device_type, dtype=torch.bfloat16, enabled=device_type == "cuda"):
            hidden = compute_lm_hidden_states(
                model._esmc, features["input_ids"], features["asym_id"], features["residue_index"],
                features["mol_type"], features["token_attention_mask"],
            )
        with _seed_context(seed):
            output = model(
                **features, lm_hidden_states=hidden, num_loops=20, num_sampling_steps=100,
                num_diffusion_samples=1, msa_max_depth=1, msa_column_mask_rate=0.0,
                msa_subsample_at_inference=False,
            )
    return builder.decode(output, features, chains, num_diffusion_samples=1)


def is_rescued(model_tm: float, base_tm: float) -> bool:
    return (model_tm > 0.5) and ((model_tm - base_tm) > 0.1)


def summarize_venn(rows: list[dict]) -> tuple[list[dict], dict]:
    counts: Counter[tuple[int, int, int]] = Counter()
    ef2_improved = ef2_degraded = 0
    for row in rows:
        base = float(row["default_esmfold_tm"])
        p1 = float(row["prime_esm2_tm"])
        d2 = float(row["default_esmfold2_tm"])
        p2 = float(row["prime_esmfold2_tm"])
        flags = (
            int(is_rescued(p1, base)),
            int(is_rescued(d2, base)),
            int(is_rescued(p2, base)),
        )
        counts[flags] += 1
        delta2 = p2 - d2
        ef2_improved += int(delta2 > 0.1)
        ef2_degraded += int(delta2 < -0.1)

    region_order = [
        (1, 1, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1),
        (1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, 0),
    ]
    venn_rows = [
        {"ESMPrime": a, "ESMFold2": b, "ESMFold2-Prime": c, "targets": counts[(a, b, c)]}
        for (a, b, c) in region_order
    ]
    totals = {
        "n": len(rows),
        "ESMPrime_rescued": sum(v for (a, _, _), v in counts.items() if a),
        "ESMFold2_rescued": sum(v for (_, b, _), v in counts.items() if b),
        "ESMFold2_Prime_rescued": sum(v for (_, _, c), v in counts.items() if c),
        "ESMFold2_Prime_vs_ESMFold2_delta_gt_0p1": ef2_improved,
        "ESMFold2_Prime_vs_ESMFold2_delta_lt_minus_0p1": ef2_degraded,
    }
    return venn_rows, totals


def _norm_tid(tid: str) -> str:
    if "_" in tid:
        pdb, chain = tid.split("_", 1)
        return f"{pdb.lower()}_{chain}"
    return tid.lower()


def _resolve_native_pdb(native_dir: Path, tid: str) -> Path:
    for cand in (tid, _norm_tid(tid), tid.upper()):
        p = native_dir / f"{cand}.pdb"
        if p.is_file():
            return p
    return native_dir / f"{tid}.pdb"


def cmd_predict_and_score(args: argparse.Namespace) -> None:
    import torch
    from esm.models.esmfold2 import ESMFold2InputBuilder

    usalign_bin = args.usalign or shutil.which("USalign") or shutil.which("usalign")
    if not usalign_bin:
        raise FileNotFoundError("USalign executable not found; pass --usalign PATH.")

    records = read_fasta(args.fasta)
    fig1: dict[str, dict] = {}
    if args.fig1_targets_tsv:
        for r in read_tsv(args.fig1_targets_tsv):
            tid = r.get("target_id") or f"{r['pdb_id']}_{r['chain_id']}"
            norm = {
                "target_id": tid,
                "date_group": r.get("date_group", ""),
                "default_tm": r.get("default_tm") or r["esmfold_tm_score"],
                "prime_tm": r.get("prime_tm") or r["esmprime_tm_score"],
            }
            fig1[tid] = norm
            fig1[_norm_tid(tid)] = norm
    stock_dir = args.output_dir / "predictions_esmfold2"
    prime_dir = args.output_dir / "predictions_esmfold2_prime"
    stock_dir.mkdir(parents=True, exist_ok=True)
    prime_dir.mkdir(parents=True, exist_ok=True)

    esmc_lora_dir = args.esmc_lora_dir.resolve()
    builder = ESMFold2InputBuilder()

    scores_by_cond: dict[str, dict[str, float]] = {"default_esmfold2": {}, "prime_esmfold2": {}}
    for cond_name, out_dir, adapter in (
        ("default_esmfold2", stock_dir, None),
        ("prime_esmfold2", prime_dir, args.adapter),
    ):
        need_any = any(
            args.overwrite or not all((out_dir / f"{tid}.seed{s}.pdb").is_file() for s in (0, 1, 2))
            for tid, _ in records
        )
        model = load_esmfold2_model(adapter, esmc_lora_dir, multichain=False) if need_any else None
        for tid, seq in records:
            native_pdb = _resolve_native_pdb(args.native_dir, tid)
            seed_tms = []
            for seed in (0, 1, 2):
                out_pdb = out_dir / f"{tid}.seed{seed}.pdb"
                if not out_pdb.is_file() or args.overwrite:
                    result = fold_monomer_once(model, builder, seq.upper(), seed)
                    result.complex.to_protein_complex().normalize_chain_ids_for_pdb().to_pdb(out_pdb)
                seed_tms.append(usalign_native_tm(out_pdb, native_pdb, usalign_bin))
            scores_by_cond[cond_name][tid] = statistics.mean(seed_tms)
        if model is not None:
            del model
            gc.collect()
            torch.cuda.empty_cache()

    rows: list[dict] = []
    for target_id, seq in records:
        d2_tm = scores_by_cond["default_esmfold2"][target_id]
        p2_tm = scores_by_cond["prime_esmfold2"][target_id]
        if fig1:
            f1 = fig1.get(target_id) or fig1[_norm_tid(target_id)]
            base_tm = float(f1["default_tm"])
            p1_tm = float(f1["prime_tm"])
            rows.append(
                {
                    "target_id": target_id,
                    "date_group": f1.get("date_group", ""),
                    "sequence_length": len(seq),
                    "seed_count": 3,
                    "default_esmfold_tm": base_tm,
                    "prime_esm2_tm": p1_tm,
                    "prime_esm2_delta_vs_esmfold": p1_tm - base_tm,
                    "prime_esm2_rescue": is_rescued(p1_tm, base_tm),
                    "default_esmfold2_tm": d2_tm,
                    "default_esmfold2_rescue": is_rescued(d2_tm, base_tm),
                    "prime_esmfold2_tm": p2_tm,
                    "prime_esmfold2_delta": p2_tm - d2_tm,
                    "prime_esmfold2_rescue": is_rescued(p2_tm, base_tm),
                }
            )
        else:
            rows.append(
                {
                    "target_id": target_id,
                    "sequence_length": len(seq),
                    "seed_count": 3,
                    "default_esmfold2_tm": d2_tm,
                    "prime_esmfold2_tm": p2_tm,
                    "prime_esmfold2_delta": p2_tm - d2_tm,
                }
            )

    write_tsv(args.output_dir / "bc_per_target_tm_scores_and_rescues.tsv", rows)
    if fig1:
        venn_rows, totals = summarize_venn(rows)
        write_tsv(args.output_dir / "b_venn_regions.tsv", venn_rows)
        print(json.dumps({"totals": totals, "venn_regions": venn_rows}, indent=2))
    else:
        deltas = [r["prime_esmfold2_delta"] for r in rows]
        summary = {
            "n": len(rows),
            "default_esmfold2_mean_tm": statistics.mean(r["default_esmfold2_tm"] for r in rows),
            "prime_esmfold2_mean_tm": statistics.mean(r["prime_esmfold2_tm"] for r in rows),
            "ESMFold2_Prime_vs_ESMFold2_delta_gt_0p1": sum(d > 0.1 for d in deltas),
            "ESMFold2_Prime_vs_ESMFold2_delta_lt_minus_0p1": sum(d < -0.1 for d in deltas),
        }
        print(json.dumps({"totals": summary}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fasta", type=Path, required=True, help="EF-Low640 FASTA.")
    parser.add_argument("--native-dir", type=Path, required=True, help="Directory with <target_id>.pdb references.")
    parser.add_argument("--adapter", type=Path, required=True, help="Path to esmfold2prime.adapter.pt.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fig1-targets-tsv", type=Path,
                        help="Optional Figure 1 bcd_targets.tsv or Supplementary Data 1 CSV (required for 3-way Venn).")
    parser.add_argument("--esmc-lora-dir", type=Path, default=Path(__file__).resolve().parents[2],
                        help="Directory containing esmc_lora.py (default: repo root).")
    parser.add_argument("--usalign")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    cmd_predict_and_score(args)


if __name__ == "__main__":
    main()
