#!/usr/bin/env python3
"""Generate Figure 5d FoldBench antibody-antigen DockQ and interface-change tables.

Protocol:
  - Load Biohub ESMC-6B (BF16, SDPA for multichain) and ESMFold2 (FP32) once for
    `stock_split` (Default ESMFold2, no adapter) and once for `tuned_split`
    (ESMFold2-Prime with rank-16 ESMC LoRA adapter).
  - For each FoldBench antibody-antigen biological assembly (87 complexes), predict
    multiple seeds/samples and select the condition-specific highest-pTM prediction.
  - Score antibody-antigen interfaces with `DockQ --json --short` to compute mean
    DockQ, fnat, and iRMSD across antibody-antigen interfaces, and flag complexes
    with `mean_dockq_gain_ge_0_25 = int(dockq_mean_delta >= 0.25)`.

Outputs:
  - d_foldbench_target_scores.tsv
  - d_foldbench_interface_changes.tsv
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_esmfold2_eflow640 import load_esmfold2_model


def read_tsv(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_dockq_interfaces(pred_cif: Path, native_cif: Path, dockq_bin: str, out_json: Path) -> dict:
    subprocess.run(
        [dockq_bin, str(pred_cif), str(native_cif), "--json", str(out_json), "--short"],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(out_json.read_text())
    return payload.get("best_result", {})


def mean_interface_metrics(interfaces: dict, ab_ag_pairs: set[frozenset[str]] | None = None) -> dict:
    selected = []
    for key, metrics in interfaces.items():
        if ab_ag_pairs is not None:
            if "chain1" in metrics and "chain2" in metrics:
                pair = frozenset((str(metrics["chain1"]), str(metrics["chain2"])))
            elif ":" in key:
                pair = frozenset(key.split(":"))
            elif len(key) == 2:
                pair = frozenset((key[0], key[1]))
            else:
                pair = frozenset(metrics.get("native_chains", ()))
            if pair not in ab_ag_pairs:
                continue
        selected.append(metrics)
    if not selected:
        selected = list(interfaces.values())
    return {
        "interface_count": len(selected),
        "dockq_mean": statistics.mean(float(m["DockQ"]) for m in selected),
        "dockq_min": min(float(m["DockQ"]) for m in selected),
        "dockq_max": max(float(m["DockQ"]) for m in selected),
        "fnat_mean": statistics.mean(float(m["fnat"]) for m in selected),
        "irmsd_mean": statistics.mean(float(m["iRMSD"]) for m in selected),
    }


def predict_complex_top_ptm(
    model,
    builder,
    fasta_path: Path,
    out_dir: Path,
    target: str,
    seeds: list[int],
    samples: int,
    overwrite: bool,
) -> tuple[Path, float]:
    import torch
    from Bio import SeqIO
    from esm.models.esmfold2 import ProteinInput, StructurePredictionInput
    from esm.utils.structure.protein_complex import SINGLE_LETTER_CHAIN_IDS

    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / f"{target}.top_ptm.json"
    if meta_path.is_file() and not overwrite:
        info = json.loads(meta_path.read_text())
        if Path(info["cif"]).is_file():
            return Path(info["cif"]), float(info["ptm"])

    sequences = [str(rec.seq).upper() for rec in SeqIO.parse(str(fasta_path), "fasta")]
    structure_input = StructurePredictionInput(
        sequences=[ProteinInput(id=ch, sequence=seq) for ch, seq in zip(SINGLE_LETTER_CHAIN_IDS, sequences)]
    )

    best_cif: Path | None = None
    best_ptm = float("-inf")
    with torch.inference_mode():
        for seed in seeds:
            results = builder.fold(
                model, structure_input, seed=seed, num_loops=20, num_sampling_steps=100,
                num_diffusion_samples=samples, lm_mask_pct=0.0, lm_dropout=0.0,
                msa_max_depth=None, msa_column_mask_rate=0.0,
            )
            for idx, res in enumerate([results] if samples == 1 else results):
                cif_path = out_dir / f"{target}.seed{seed}.sample{idx}.cif"
                cif_path.write_text(res.complex.to_mmcif())
                ptm = float(res.ptm)
                if ptm > best_ptm:
                    best_ptm = ptm
                    best_cif = cif_path
    assert best_cif is not None
    meta_path.write_text(json.dumps({"cif": str(best_cif), "ptm": best_ptm}, indent=2) + "\n")
    return best_cif, best_ptm


def summarize_interface_changes(rows: list[dict]) -> dict:
    gained = [r for r in rows if float(r["dockq_mean_delta"]) >= 0.25]
    summary = {
        "n_complexes": len(rows),
        "stock_mean_dockq": statistics.mean(float(r["stock_dockq_mean"]) for r in rows),
        "prime_mean_dockq": statistics.mean(float(r["prime_dockq_mean"]) for r in rows),
        "n_gain_ge_0_25": len(gained),
        "gained_targets": [r["target"] for r in gained],
    }
    if gained and "antibody_chain_lddt_delta" in gained[0]:
        summary["gained_medians"] = {
            "antibody_chain_lddt_delta": statistics.median(float(r["antibody_chain_lddt_delta"]) for r in gained),
            "antigen_chain_lddt_delta": statistics.median(float(r["antigen_chain_lddt_delta"]) for r in gained),
            "fnat_mean_delta": statistics.median(float(r["fnat_mean_delta"]) for r in gained),
            "irmsd_mean_delta": statistics.median(float(r["irmsd_mean_delta"]) for r in gained),
        }
    return summary


def cmd_predict_and_score(args: argparse.Namespace) -> None:
    import torch
    from esm.models.esmfold2 import ESMFold2InputBuilder

    dockq_bin = args.dockq or shutil.which("DockQ")
    if not dockq_bin:
        raise FileNotFoundError("DockQ executable not found; pass --dockq PATH.")

    manifest = read_tsv(args.manifest_tsv)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    dockq_dir = args.output_dir / "dockq_json"
    dockq_dir.mkdir(parents=True, exist_ok=True)
    builder = ESMFold2InputBuilder()

    selected_cifs: dict[str, dict[str, Path]] = {"stock": {}, "prime": {}}
    for cond, adapter in (("stock", None), ("prime", args.adapter)):
        out_dir = args.output_dir / f"predictions_{cond}"
        model = load_esmfold2_model(adapter, args.esmc_lora_dir.resolve(), multichain=True)
        for row in manifest:
            target = row["target"]
            best_cif, _ = predict_complex_top_ptm(
                model, builder, Path(row["fasta"]), out_dir, target, seeds, args.samples, args.overwrite
            )
            selected_cifs[cond][target] = best_cif
        del model
        gc.collect()
        torch.cuda.empty_cache()

    target_rows: list[dict] = []
    change_rows: list[dict] = []
    for row in manifest:
        target = row["target"]
        native_cif = Path(row["native_cif"])
        ab_ag_pairs = None
        if row.get("ab_ag_interfaces"):
            ab_ag_pairs = {frozenset(p.split(":")) for p in row["ab_ag_interfaces"].split(";") if p}

        stock_m = mean_interface_metrics(
            run_dockq_interfaces(selected_cifs["stock"][target], native_cif, dockq_bin, dockq_dir / f"{target}.stock.json"),
            ab_ag_pairs,
        )
        prime_m = mean_interface_metrics(
            run_dockq_interfaces(selected_cifs["prime"][target], native_cif, dockq_bin, dockq_dir / f"{target}.prime.json"),
            ab_ag_pairs,
        )
        delta_dockq = prime_m["dockq_mean"] - stock_m["dockq_mean"]
        target_rows.append(
            {
                "selection": "condition_top_ptm",
                "comparator": "stock_split",
                "target": target,
                "stock_interface_count": stock_m["interface_count"],
                "prime_interface_count": prime_m["interface_count"],
                "interface_count_delta": prime_m["interface_count"] - stock_m["interface_count"],
                "stock_dockq_mean": stock_m["dockq_mean"],
                "prime_dockq_mean": prime_m["dockq_mean"],
                "dockq_mean_delta": delta_dockq,
                "stock_dockq_min": stock_m["dockq_min"],
                "prime_dockq_min": prime_m["dockq_min"],
                "dockq_min_delta": prime_m["dockq_min"] - stock_m["dockq_min"],
            }
        )
        change_rows.append(
            {
                "target": target,
                "stock_dockq_mean": stock_m["dockq_mean"],
                "prime_dockq_mean": prime_m["dockq_mean"],
                "dockq_mean_delta": delta_dockq,
                "fnat_mean_delta": prime_m["fnat_mean"] - stock_m["fnat_mean"],
                "irmsd_mean_delta": prime_m["irmsd_mean"] - stock_m["irmsd_mean"],
                "mean_dockq_gain_ge_0_25": int(delta_dockq >= 0.25),
            }
        )

    write_tsv(args.output_dir / "d_foldbench_target_scores.tsv", target_rows)
    write_tsv(args.output_dir / "d_foldbench_interface_changes.tsv", change_rows)
    print(json.dumps(summarize_interface_changes(change_rows), indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-tsv", type=Path, required=True,
                        help="TSV with target, fasta, native_cif (and optional ab_ag_interfaces e.g. A:B;A:C).")
    parser.add_argument("--adapter", type=Path, required=True, help="Path to esmfold2prime.adapter.pt.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--esmc-lora-dir", type=Path, default=Path(__file__).resolve().parents[2],
                        help="Directory containing esmc_lora.py (default: repo root).")
    parser.add_argument("--seeds", default="0,1,2,3,4", help="Comma-separated seeds.")
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--dockq")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    cmd_predict_and_score(args)


if __name__ == "__main__":
    main()
